import unittest
from dataclasses import replace
from pathlib import Path

from ifsim import (AttentionConfig, DEVICES, Model, Plan, PROFILES, Request, Scenario,
                   analyze, latent_cost, predict, search, sensitivity)
from ifsim.schedule import Incompatible
from ifsim.sparse import gather

ROOT = Path(__file__).resolve().parents[1]/"examples"/"models"
DSA = replace(Model.from_hf(ROOT/"deepseek-v32"), index_top=5)
GPU = DEVICES["b200"]
HW = GPU.hardware()
P = Plan(tp=8)
CFG = AttentionConfig("split_kv", q_tile=4, kv_tile=4, dsa_layout="recent", dsa_fusion=2)
OPTS = dict(device=GPU, quant="fp8", attention_backend="split_kv", performance_model="hardware_aware",
            attention_kv_tile=4, dsa_layout="recent", dsa_fusion=2, dsa_sort="radix",
            dsa_transaction_bytes=256, dsa_gather_latency_ns=100, dsa_gather_parallelism=8,
            dsa_fusion_mode="materialized", dsa_barrier_ns=5, block=4, kernel_details=True)


def cost(cfg, q=4, h=7, **kwargs):
    return latent_cost(DSA, 1, q, h, 4, HW, config=cfg, block=4, **kwargs)


class DSACostTests(unittest.TestCase):
    def test_sort_rows(self):
        for method in ("bitonic", "radix"):
            cfg = replace(CFG, dsa_sort=method)
            self.assertNotIn("index_sort", cost(cfg, q=5, h=0))
            self.assertNotIn("index_sort", latent_cost(replace(DSA, window=4), 1, 3, 7, 4, HW, config=cfg))
            self.assertNotIn("index_sort", latent_cost(replace(DSA, index_top=1), 1, 3, 7, 4, HW, config=cfg))
            r = cost(cfg, q=4, h=3)
            sort, _, stats = r["index_sort"]
            self.assertEqual(stats["sort_items"], 10)
            self.assertEqual(r["index_topk"], cost(CFG, q=4, h=3)["index_topk"])
            if method == "bitonic":
                self.assertEqual(sort.flops, 2*3*4*6)
                self.assertEqual(sort.hbm_bytes, 80)
                self.assertEqual(stats["shared_per_cta"], 32)
            else:
                self.assertEqual(sort.hbm_bytes, 320)
                self.assertEqual(stats["workspace_bytes"], 40)
            self.assertIn("index_sort", cost(cfg, q=1, h=5, decode=True))

    def test_page_transactions(self):
        for block in (0, 1, 3, 8):
            for width in (2, 6, 128, 586, 640):
                for unit in (1, 32, 256):
                    for a, b in ((0, 1), (2, 5), (5, 17), (7, 24)):
                        units = set()
                        for i in range(a, b):
                            page, pos = divmod(i, block) if block else (0, i)
                            units.update((page, j) for j in range(pos*width//unit,
                                                                  ((pos+1)*width-1)//unit+1))
                        segments, extra = gather([(a, b)], width, unit, block)
                        self.assertEqual(extra, len(units)*unit-(b-a)*width)
                        self.assertEqual(segments, (b-1)//block-a//block+1 if block else 1)

    def test_latency_roof_and_reuse(self):
        cfg = replace(CFG, dsa_transaction_bytes=256, dsa_gather_latency_ns=1000,
                      dsa_gather_parallelism=2)
        a = cost(cfg, q=1, h=7, decode=True, kv_width=1, kv_group_size=128)["mla_decode"]
        b = cost(cfg, q=1, h=7, decode=True, kv_width=1, kv_group_size=128,
                 scenario=Scenario(l2_reuse=0))["mla_decode"]
        self.assertEqual(a[2]["gather_segments"], 12)
        self.assertEqual(a[1]["dominant"], "gather")
        self.assertEqual(a[1]["us"], 6)
        self.assertEqual(a[2]["gather_l2_extra"], 4*a[2]["gather_hbm_extra"])
        self.assertEqual(b[2]["gather_hbm_extra"], b[2]["gather_l2_extra"])
        self.assertEqual(b[0].hbm_bytes, b[1]["l2_bytes"])
        self.assertEqual(a[2]["history_read_bytes"], 4*586)

    def test_scattered_and_contiguous(self):
        a = replace(CFG, dsa_fusion=1, dsa_transaction_bytes=256)
        b = replace(a, dsa_layout="scattered")
        for cfg, segments in ((a, 4), (b, 20)):
            w, e, st = cost(cfg, q=1)["mla_prefill"]
            self.assertEqual(st["gather_segments"], segments)
            self.assertEqual(st["gather_l2_extra"], segments*128)
            self.assertEqual(w.flops, 4*8*640)
        dense = cost(b, q=1, h=3)["mla_prefill"][2]
        self.assertEqual(dense["gather_segments"], 4)

    def test_metadata_and_barriers(self):
        cfg = replace(CFG, dsa_fusion_mode="streaming", dsa_barrier_ns=5)
        a = cost(cfg)
        b = cost(replace(cfg, dsa_fusion_mode="materialized"))
        # Two groups, each union has 6 IDs, 12 mask bits, plus a group pointer table.
        packed = 2*(6*4+2)+3*4
        u = b["dsa_union"]
        self.assertEqual(u[2]["workspace_bytes"], packed)
        self.assertEqual(u[0].hbm_bytes, 4*20+packed)
        self.assertEqual(a["mla_prefill"][2]["fusion_ops"], 4*u[0].flops)
        self.assertEqual(b["mla_prefill"][2]["fusion_ops"], 0)
        self.assertEqual(b["mla_prefill"][2]["gather_metadata_bytes"], packed)
        self.assertEqual(a["mla_prefill"][2]["fusion_stall_us"], 0.02)
        self.assertAlmostEqual(u[1]["us"], max(u[1]["resource_us"].values())+0.02)
        self.assertEqual(a["mla_prefill"][2]["fusion_mask_ops"], 4*24)
        self.assertNotIn("dsa_union", cost(replace(cfg, dsa_fusion_mode="materialized"), q=1, decode=True))
        self.assertNotIn("dsa_union", cost(replace(cfg, dsa_fusion_mode="materialized", dsa_fusion=1)))

    def test_planner_peak_and_breakdown(self):
        r = predict(DSA, P, prompt=11, output=1, **OPTS)
        base = predict(DSA, P, prompt=11, output=1, **dict(OPTS, dsa_sort="presorted",
                       dsa_fusion_mode="basic", dsa_barrier_ns=0))
        report = r.chunk_report[0]
        peak = max(k["attention"].get("workspace_bytes", 0) for k in report["kernels"]
                   if "attention" in k)
        self.assertEqual(r.prefill_work["attention_workspace_bytes"], peak)
        self.assertEqual(r.peak.activation-base.peak.activation, peak)
        self.assertAlmostEqual(report["index_ms"], sum(r.prefill_ms[x] for x in
                               ("index_score", "index_topk", "index_sort")))
        self.assertAlmostEqual(report["attention_ms"], r.prefill_ms["dsa_union"]+r.prefill_ms["mla_prefill"])
        self.assertEqual(r.prefill_work["attention_sort_items"], 61*6*5)

    def test_replay(self):
        opts = dict(OPTS, prefill_chunk_size=6, sliding_window=10, kv_dtype="fp8", kv_group_size=128)
        s = predict(DSA, P, prompt=15, output=4, exact_decode=True, **opts)
        r = predict(DSA, P, requests=[Request("a", 15, 4)], **opts)
        self.assertAlmostEqual(s.ttft_ms, r.ttft_ms)
        self.assertAlmostEqual(s.tpot_ms, r.tpot_ms)
        self.assertEqual(s.decode_work["attention_sort_items"], 61*5)
        self.assertNotIn("dsa_union", s.decode_ms)
        self.assertEqual(s.decode_work["attention_workspace_bytes"], 4*16*2*514)
        for row in r.timeline:
            self.assertAlmostEqual(row["ms"], sum(row["ops_ms"].values()))

    def test_mode_search_and_sensitivity(self):
        opts = dict(OPTS, prompt=12, output=3)
        del opts["dsa_fusion_mode"]
        rows = search(DSA, 8, batches=[1], dsa_fusion_modes=["materialized", "streaming"], **opts)
        self.assertEqual({x.execution["attention"]["dsa_fusion_mode"] for x in rows},
                         {"streaming", "materialized"})
        sweep = sensitivity(DSA, P, "dsa_sort", ["presorted", "bitonic", "radix"], **OPTS)
        self.assertEqual(len(sweep), 3)
        self.assertIn("index_sort", analyze(DSA, P, prompt=15, **OPTS)["prediction"]["prefill_ms"])

    def test_validation(self):
        for options in (dict(dsa_sort="other"), dict(dsa_transaction_bytes=96),
                        dict(dsa_gather_parallelism=0), dict(dsa_gather_latency_ns=float("nan")),
                        dict(dsa_fusion_mode="other"), dict(dsa_barrier_ns=-1)):
            with self.assertRaises(ValueError):
                replace(CFG, **options)
        with self.assertRaises(Incompatible):
            latent_cost(replace(DSA, index_top=65536), 1, 1, 70000, 4, HW, decode=True,
                        config=replace(CFG, dsa_sort="bitonic"), profile=PROFILES["b200_sxm"])
        with self.assertRaises(ValueError):
            search(DSA, 8, dsa_fusion_modes=["streaming"], **OPTS)
