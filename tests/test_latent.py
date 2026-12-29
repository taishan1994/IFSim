import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import (AttentionConfig, DEVICES, Model, Plan, PROFILES, Request, Scenario,
                   analyze, latent_cost, predict, search, sensitivity)
from ifsim.schedule import Incompatible

SPARSE = Model.from_hf(Path(__file__).resolve().parents[1]/"examples"/"models"/"deepseek-v32")
DENSE = replace(SPARSE, index_dim=0, index_top=0, index_heads=0)
GPU = DEVICES["b200"]
HW = GPU.hardware()
P = Plan(tp=8)
OPTS = dict(device=GPU, attention_backend="split_kv", block=16, quant="fp8",
            performance_model="hardware_aware", kernel_details=True)


class LatentTests(unittest.TestCase):
    def test_causal_geometry(self):
        cfg = AttentionConfig("flash", 4, 3)
        for h in (0, 2, 13):
            for q in (1, 3, 9):
                for m in (DENSE, replace(SPARSE, index_top=5)):
                    rows = [min(n, m.index_top or n) for n in range(h+1, h+q+1)]
                    costs = latent_cost(m, 2, q, h, 4, HW, config=cfg)
                    core, _, st = costs["mla_prefill"]
                    self.assertEqual(st["pairs"], 8*sum(rows))
                    self.assertEqual(st["online_updates"], 8*sum((x+2)//3 for x in rows))
                    self.assertGreaterEqual(st["padded_pairs"], st["pairs"])
                    self.assertEqual(core.flops, 2*st["padded_pairs"]*(192+128))
                    if m.index_top:
                        score, _, index = costs["index_score"]
                        valid = 2*sum(range(h+1, h+q+1))
                        self.assertEqual(index["index_candidates"], valid)
                        self.assertEqual(costs["index_topk"][0].hbm_bytes, 4*valid+16*sum(rows))
                        self.assertEqual(st["index_id_bytes"], 8*sum(rows))
                        self.assertGreaterEqual(score.flops, 2*valid*64*128)

    def test_absorbed_decode(self):
        cfg = AttentionConfig("split_kv", splits=8)
        costs = latent_cost(DENSE, 1, 1, 128, 16, HW, config=cfg, decode=True)
        core, _, st = costs["mla_decode"]
        self.assertEqual(st["pairs"], 16*129)
        self.assertEqual(st["history_read_bytes"], 128*576*2)
        self.assertEqual(core.flops, 2*16*192*1088)
        self.assertEqual(st["workspace_bytes"], 4*16*3*514)
        self.assertEqual(costs["split_kv_reduce"][0].hbm_bytes, 4*16*3*514+2*16*512)
        single = latent_cost(DENSE, 1, 1, 0, 16, HW, config=cfg, decode=True)
        self.assertNotIn("split_kv_reduce", single)
        self.assertEqual(single["mla_decode"][2]["history_read_bytes"], 0)

    def test_sparse_cap_and_index(self):
        cfg = AttentionConfig("split_kv", splits=64)
        for h in (4096, 8192):
            costs = latent_cost(SPARSE, 1, 1, h, 16, HW, config=cfg, decode=True,
                                kv_width=1, kv_group_size=128)
            st = costs["mla_decode"][2]
            self.assertEqual(st["splits"], 32)
            self.assertEqual(st["history_read_bytes"], 2047*(576+10))
            self.assertEqual(st["pairs"], 16*2048)
            self.assertEqual(costs["index_score"][2]["history_read_bytes"], h*130)
            self.assertEqual(costs["index_score"][2]["index_candidates"], h+1)

    def test_layout(self):
        def calc(layout, decode, reuse=1):
            cfg = AttentionConfig("paged", dsa_layout=layout)
            return latent_cost(SPARSE, 1, 1 if decode else 5, 8192, 16, HW, config=cfg,
                               scenario=Scenario(l2_reuse=reuse), block=16, decode=decode)
        a, b = calc("compact", True), calc("scattered", True)
        self.assertEqual(a["mla_decode"][2]["page_lookups"], 16*128+1)
        self.assertEqual(b["mla_decode"][2]["page_lookups"], 16*512+1)
        self.assertEqual(a["mla_decode"][0].flops, b["mla_decode"][0].flops)
        self.assertLess(calc("compact", False)["mla_prefill"][0].hbm_bytes,
                        calc("scattered", False)["mla_prefill"][0].hbm_bytes)
        self.assertEqual(calc("compact", False, 0)["mla_prefill"][0],
                         calc("scattered", False, 0)["mla_prefill"][0])

    def test_planner_and_capacity(self):
        m = replace(SPARSE, index_top=80)
        a = predict(m, P, prompt=256, output=2, kv_splits=1, **OPTS)
        b = predict(m, P, prompt=256, output=2, kv_splits=8, **OPTS)
        self.assertEqual(a.ttft_ms, b.ttft_ms)
        self.assertEqual(b.peak.activation-a.peak.activation, 4*16*2*514)
        self.assertEqual(b.decode_work["attention_index_candidates"], 61*257)
        self.assertEqual(b.decode_work["attention_index_selected"], 61*80)
        self.assertEqual(b.decode_work["history_read_bytes"], 61*2*(256*128+79*576))
        self.assertEqual(b.decode_work["attention_workspace_bytes"], 4*16*2*514)
        self.assertIn("split_kv_reduce", b.decode_ms)
        self.assertEqual(b.peak.cache, a.peak.cache)
        self.assertEqual(b.peak.cache, 17*(16*61*704*2+4))

    def test_chunked_quantized_replay(self):
        for m in (DENSE, replace(SPARSE, index_top=70)):
            opts = dict(OPTS, kv_dtype="fp8", kv_group_size=128, prefill_chunk_size=48)
            r = predict(m, P, prompt=129, output=4, exact_decode=True, **opts)
            t = predict(m, P, requests=[Request("a", 129, 4)], **opts)
            self.assertAlmostEqual(r.ttft_ms, t.ttft_ms)
            self.assertAlmostEqual(r.tpot_ms, t.tpot_ms)
            self.assertAlmostEqual(sum(x["work"]["kv_scale_bytes"] for x in t.timeline),
                                   r.prefill_work["kv_scale_bytes"]+3*r.decode_work["kv_scale_bytes"])
            self.assertEqual(r.prefill_work["attention_pairs"],
                             61*16*sum(min(i, m.index_top or i) for i in range(1, 130)))

    def test_mixed(self):
        t = predict(SPARSE, Plan(tp=8, batch=2), requests=[Request("a", 128, 4), Request("b", 260, 2)],
                    prefill_chunk_size=128, target_tpot_ms=30, **OPTS)
        mixed = t.timeline[1]
        self.assertTrue({"mla_prefill", "mla_decode", "index_score", "split_kv_reduce"}
                        <= mixed["ops_ms"].keys())
        local = sum(k["us"]*k["count"] for k in mixed["kernels"])/1000
        comm = sum(mixed["ops_ms"][op] for op in ("embedding_reduce", "attention_reduce", "ffn_reduce"))
        self.assertAlmostEqual(local, mixed["work"]["local_ms"])
        self.assertAlmostEqual(mixed["ms"], local+comm)

    def test_analysis_and_search(self):
        opts = dict(OPTS, prompt=256, output=3)
        self.assertEqual(len(sensitivity(SPARSE, P, "index_top", [64, 128], **opts)), 2)
        self.assertEqual(len(sensitivity(SPARSE, P, "dsa_layout", ["compact", "scattered"], **opts)), 2)
        self.assertEqual(analyze(SPARSE, P, **opts)["prediction"]["execution"]["attention"]["block"], 16)
        rows = search(SPARSE, 8, batches=[1], kv_split_sizes=[1, 2], **opts)
        self.assertEqual({x.execution["attention"]["splits"] for x in rows}, {1, 2})

    def test_guards(self):
        with self.assertRaises(Incompatible):
            latent_cost(DENSE, 1, 1, 2, 2, HW, profile=PROFILES["b200_sxm"],
                        config=AttentionConfig("flash", kv_tile=512))
        with self.assertRaises(ValueError):
            predict(DENSE, P, dsa_layout="compact", **OPTS)
        with self.assertRaises(ValueError):
            latent_cost(DENSE, 1, 2, 3, 16, HW, decode=True)
        with self.assertRaises(ValueError):
            AttentionConfig(dsa_layout="invalid")
