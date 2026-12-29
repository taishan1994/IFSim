import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import (AttentionConfig, DEVICES, Model, Plan, PROFILES, Request, Scenario,
                   analyze, attention_cost, predict, search, sensitivity)
from ifsim.schedule import Incompatible

ROOT = Path(__file__).resolve().parents[1]/"examples"/"models"
Q = Model.from_hf(ROOT/"qwen3.8-27b")
G = DEVICES["b200"]
HW = G.hardware()
PROFILE = PROFILES["b200_sxm"]
OPTS = dict(device=G, attention_backend="split_kv", block=16, kernel_details=True,
            performance_model="hardware_aware", kv_splits=4)


class AttentionBackendTests(unittest.TestCase):
    def test_tile_geometry(self):
        for history in (0, 3, 23):
            for window in (0, 1, 5, 14):
                for q in (1, 4, 11):
                    r = attention_cost(1, q, history, 4, 2, 8, HW, window=window,
                                       config=AttentionConfig("flash", 4, 3))
                    pairs = updates = 0
                    for i in range(q):
                        pos = history+i
                        left = max(0, pos+1-window) if window else 0
                        first = max(0, history+i//4*4+1-window) if window else 0
                        keys = range(left, pos+1)
                        pairs += len(keys)
                        updates += len({(x-first)//3 for x in keys})
                    self.assertEqual(r.stats["pairs"], 4*pairs)
                    self.assertEqual(r.stats["online_updates"], 4*updates)
                    self.assertGreaterEqual(r.stats["padded_pairs"], 4*pairs)
                    self.assertEqual(r.core.flops, r.stats["padded_pairs"]*32)
                    self.assertEqual(r.stats["page_bytes"], 0)
                    self.assertEqual(r.stats["workspace_bytes"], 0)

    def test_paging_and_scales(self):
        # Active history [7, 11) crosses pages 1 and 2. Current write uses page 2.
        args = dict(batch=1, query=1, history=11, heads=4, kv_heads=2, dim=8, hw=HW,
                    kv_width=1, kv_group_size=4, window=5, block=4, decode=True)
        flash = attention_cost(**args)
        paged = attention_cost(**args, config=AttentionConfig("paged"))
        self.assertEqual(paged.stats["page_lookups"], 4*2+1)
        self.assertEqual(paged.core.hbm_bytes-flash.core.hbm_bytes, 9*4)
        self.assertEqual(paged.stats["kv_scale_bytes"], 2*2*4*2*2)
        self.assertEqual(paged.stats["history_read_bytes"], 2*2*4*(8+4))

    def test_flash_reuse(self):
        args = dict(batch=1, query=8, history=4, heads=4, kv_heads=2, dim=8, hw=HW,
                    config=AttentionConfig("flash", 4, 4))
        a = attention_cost(**args)
        b = attention_cost(**args, scenario=Scenario(l2_reuse=0))
        self.assertEqual(a.stats["kv_tiles"], 4*(2+3))
        self.assertEqual(a.stats["kv_load_bytes"], 4*(8+12)*4*8)
        self.assertEqual(b.core.hbm_bytes, b.estimate["l2_bytes"])
        self.assertEqual(b.core.hbm_bytes-a.core.hbm_bytes, (4*20-2*12)*4*8)
        self.assertEqual(a.stats["scalar_ops"], 4*a.stats["pairs"]+11*(a.stats["online_updates"]-32)+32*8)

    def test_partial_outputs_and_merge(self):
        args = dict(batch=2, query=1, history=128, heads=4, kv_heads=2, dim=16,
                    hw=HW, profile=PROFILE, decode=True, block=16)
        a = attention_cost(**args, config=AttentionConfig("split_kv", splits=8))
        self.assertEqual(a.stats["splits"], 3)
        self.assertEqual(a.stats["pairs"], 2*4*129)
        scratch = 2*4*3*18*4
        self.assertEqual(a.stats["workspace_bytes"], scratch)
        self.assertEqual(a.reduction.hbm_bytes, scratch+2*4*16*2)
        self.assertAlmostEqual(a.us, a.stats["core_us"]+a.stats["reduction_us"])
        b = attention_cost(**args, config=AttentionConfig("split_kv", splits=1))
        c = attention_cost(**args, config=AttentionConfig("paged"))
        self.assertEqual(b, replace(c, stats=dict(c.stats, backend="split_kv")))
        self.assertEqual(b.reduce_estimate["us"], 0)
        self.assertEqual(a.stats["history_read_bytes"], b.stats["history_read_bytes"])

    def test_static_dynamic_quantized(self):
        opts = dict(OPTS, quant="nvfp4", kv_dtype="fp8", kv_group_size=128,
                    prefill_chunk_size=64)
        r = predict(Q, prompt=129, output=4, exact_decode=True, **opts)
        t = predict(Q, requests=[Request("a", 129, 4)], **opts)
        self.assertAlmostEqual(r.ttft_ms, t.ttft_ms)
        self.assertAlmostEqual(r.tpot_ms, t.tpot_ms)
        self.assertEqual(r.prefill_work["kv_scale_bytes"], 512*(129+64+128))
        self.assertEqual(r.decode_work["kv_scale_bytes"], 512*131)
        self.assertEqual(r.peak.cache, t.timeline[-1]["peak_stage"]["cache"])
        self.assertEqual(r.decode_work["attention_workspace_bytes"], 24*3*258*4)
        self.assertEqual(t.timeline[-1]["work"]["attention_workspace_bytes"], 24*3*258*4)
        self.assertTrue(r.decode_ms["split_kv_reduce"] > 0)
        self.assertEqual(r.prefill_work["attention_pairs"], 16*24*129*130//2)
        self.assertEqual(t.timeline[-1]["work"]["history_read_bytes"], 131*(32768+512))

    def test_shared_pages_and_workspace(self):
        opts = dict(prompt=128, output=4, prefix=32, block=16, device=G)
        plan = Plan(batch=2)
        f = predict(Q, plan, attention_backend="flash", **opts)
        p = predict(Q, plan, attention_backend="paged", **opts)
        s = predict(Q, plan, attention_backend="split_kv", **opts)
        self.assertEqual(p.peak.cache-f.peak.cache, 2*9*4)
        self.assertEqual(p.peak.cache, s.peak.cache)
        self.assertEqual(s.peak.activation-p.peak.activation, 2*24*3*258*4)
        self.assertEqual(p.ttft_ms, s.ttft_ms)

    def test_mixed_and_search(self):
        r = predict(Q, Plan(batch=2), requests=[Request("a", 128, 4), Request("b", 260, 2)],
                    prefill_chunk_size=128, target_tpot_ms=30, **OPTS)
        second = r.timeline[1]
        details = [x["attention"] for x in second["kernels"] if x["op"] == "attention"]
        self.assertEqual(sorted(x["splits"] for x in details), [1, 3])
        self.assertAlmostEqual(second["ms"], sum(x["us"]*x["count"] for x in second["kernels"])/1000)
        opts = dict(OPTS, kv_splits=None, prompt=8192, output=8)
        rows = search(Q, 1, batches=[1], kv_split_sizes=[1, 2, 4, 8, 16], **opts)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0].execution["attention"]["splits"], 8)
        saturated = search(Q, 1, batches=[1], kv_split_sizes=[1, 2, 4, 8, 16],
                           attention_saturation_ctas=1, **opts)
        self.assertEqual(saturated[0].execution["attention"]["splits"], 1)
        self.assertEqual(len(sensitivity(Q, Plan(), "kv_splits", [1, 4], **opts)), 2)
        self.assertEqual(analyze(Q, **opts)["prediction"]["execution"]["attention"]["block"], 16)

    def test_legacy_and_guards(self):
        self.assertAlmostEqual(predict(Q, prompt=8192, device=G).ttft_ms, 204.80535515534368)
        for bad in (dict(attention_backend="other"), dict(kv_splits=3), dict(attention_q_tile=0),
                    dict(attention_backend="split_kv", kv_splits=-1)):
            with self.assertRaises(ValueError):
                predict(Q, **bad)
        with self.assertRaises(Incompatible):
            predict(Q, attention_q_tile=1024, **OPTS)
        with self.assertRaises(ValueError):
            predict(Q, dsa_layout="compact", **OPTS)
        with self.assertRaises(ValueError):
            search(Q, 1, kv_split_sizes=[1, 2], **OPTS)
