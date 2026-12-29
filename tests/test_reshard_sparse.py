import unittest
from pathlib import Path
from dataclasses import replace

from ifsim import Model, Plan, Request, SYSTEMS, predict, reshard_kv, search
from ifsim.attention import AttentionConfig
from ifsim.reshard import position_counts
from ifsim.sparse import positions, sparse_groups


GQA = Model(128, 2, 8, 2, 16, 256, 512, 4096)
SOURCE = Plan(tp=2, cp=3)
TARGET = Plan(tp=4, cp=2, dcp=2)
DSA = Model(128, 1, 8, 8, 16, 256, 256, 4096, latent=32, rope=8, nope=16,
            value=16, index_heads=2, index_top=15, index_dim=8)
LAYOUT = Plan(tp=2, cp=2, pcp=2, dcp=2)
OPTIONS = dict(prompt=65, output=3, attention_backend="split_kv", kv_splits=2,
               attention_kv_tile=2, dsa_layout="recent", dsa_transaction_bytes=256,
               dsa_gather_latency_ns=100, dsa_gather_parallelism=4, dsa_sort="radix")


class Redistribution(unittest.TestCase):
    def test_intersections(self):
        from collections import Counter
        for a, b in [(3, 4), (6, 4), (4, 1), (1, 7)]:
            for start in range(10):
                self.assertEqual({(i, j): n for i, j, n in position_counts(start, 31, a, b)},
                                 Counter((x % a, x % b) for x in range(start, 31)))

    def test_gqa_flow(self):
        e = reshard_kv(GQA, SOURCE, TARGET, 17, startup_us=2)
        self.assertEqual((e["bytes"], e["max_send_bytes"], e["max_receive_bytes"]),
                         (4352, 768, 640))
        self.assertEqual(e["startup_ms"], .008)
        flow = {(x["src"], x["dst"]): x["bytes"] for x in e["flows"]}
        for h in range(2):
            for i in range(3):
                for j in range(4):
                    n = sum(t % 3 == i and t % 4 == j for t in range(17))
                    self.assertEqual(flow[2*i+h, 6+4*(j % 2)+2*h+j//2], 128*n)

    def test_replication_pages_and_window(self):
        e = reshard_kv(replace(GQA, window=9), replace(SOURCE, pp=2),
                       Plan(tp=4, pcp=2, cp=2), 17, block=4, page_bytes=4,
                       topology=SYSTEMS["b200_sxm"].topology())
        self.assertEqual(e["bytes"], 9*256*4)
        self.assertEqual(e["table_bytes"], 16*2*4)
        self.assertEqual(e["target_offset"], 16)
        self.assertTrue(e["inter_node"])

    def test_quantized_latent(self):
        e = reshard_kv(DSA, SOURCE, LAYOUT, 17, kv_dtype="fp8", kv_group_size=16)
        self.assertEqual(e["bytes"], 17*(40+8+2*(3+1))*2)
        self.assertEqual(sum(x["bytes"] for x in e["flows"]), e["bytes"])

    def test_recurrent_state(self):
        model = Model.from_hf(Path(__file__).resolve().parents[1]/"examples/models/qwen3.8-27b")
        for tokens in (17, 513):
            event = reshard_kv(model, Plan(tp=2), Plan(tp=4, cp=2), tokens)
            self.assertEqual(event["state_bytes"], 309854208)
            self.assertEqual(event["bytes"], event["state_bytes"]+event["kv_bytes"])

    def test_import_once(self):
        opts = dict(prompt=25, output=3, cached_tokens=17, prefill_chunk_size=4)
        r = predict(GQA, TARGET, **opts, kv_source=SOURCE, reshard_startup_us=2)
        local = predict(GQA, TARGET, **opts)
        self.assertAlmostEqual(r.ttft_ms-local.ttft_ms, r.execution["reshard"]["ms"])
        self.assertEqual(r.tpot_ms, local.tpot_ms)
        self.assertEqual(["kv_reshard" in row["ops_ms"] for row in r.chunk_report], [True, False])

    def test_continuous(self):
        r = predict(GQA, replace(TARGET, dp=2), requests=[Request("a", 25, 3), Request("b", 23, 2)],
                    cached_tokens=17, kv_source=SOURCE, prefill_chunk_size=4)
        self.assertEqual(r.metrics["reshard"]["bytes"], 2*4352)
        self.assertEqual([x["tokens"] for x in r.timeline if x["replica"] == 0], [4, 4, 1, 1])
        self.assertEqual(sum("reshard" in x for x in r.timeline), 2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            predict(GQA, TARGET, kv_source=SOURCE)
        with self.assertRaises(ValueError):
            predict(GQA, TARGET, kv_source=SOURCE, cached_tokens=17, requests=[Request("x", 17, 2)])
        with self.assertRaises(ValueError):
            reshard_kv(GQA, SOURCE, Plan(tp=2, dcp=2), 17)


class DistributedSparse(unittest.TestCase):
    def test_owner_union(self):
        for layout in ["recent", "striped", "sink_recent", "compact"]:
            cfg = AttentionConfig(dsa_fusion=4, dsa_layout=layout)
            for r in range(3):
                costs = sparse_groups(5, 11, 21, 9, cfg, 80, stride=3, owner=r, ranks=3)
                rows = [{x for a, b in positions(end, 21, 9, layout, 4)
                         for x in range(a, b) if x % 3 == r} for end in range(6, 39, 3)]
                self.assertEqual(costs.loaded, sum(len(set.union(*rows[i:i+4])) for i in (0, 4, 8)))
                self.assertEqual(costs.unique, len(set.union(*rows)))

    def test_random_penalty(self):
        single = predict(DSA, LAYOUT, **OPTIONS)
        fused = predict(DSA, LAYOUT, **OPTIONS, dsa_fusion=4, dsa_fusion_mode="materialized")
        for obj, loads, segments in [(single, 944, 132), (fused, 344, 36)]:
            w = obj.prefill_work
            self.assertEqual(w["attention_kv_loaded_rows"], loads)
            self.assertEqual(w["attention_gather_segments"], segments)
            self.assertAlmostEqual(w["attention_gather_latency_us"], segments/4*.1)
            self.assertIn("index_sort", obj.prefill_ms)
        self.assertEqual(fused.prefill_work["attention_fusion_saved_rows"], 600)
        self.assertIn("dsa_union", fused.prefill_ms)
        self.assertLess(fused.ttft_ms, single.ttft_ms)
        self.assertEqual(fused.tpot_ms, single.tpot_ms)

    def test_barrier_and_decode(self):
        params = dict(OPTIONS, dsa_fusion=4, dsa_fusion_mode="streaming", block=2)
        slow = predict(DSA, LAYOUT, **params, dsa_barrier_ns=100)
        base = predict(DSA, LAYOUT, **params)
        self.assertNotIn("dsa_union", slow.prefill_ms)
        self.assertGreater(slow.ttft_ms, base.ttft_ms)
        self.assertEqual(slow.tpot_ms, base.tpot_ms)
        self.assertGreater(slow.decode_work["attention_gather_segments"], 0)
        self.assertIn("cp_softmax_merge", slow.decode_ms)

    def test_joint_search(self):
        opts = dict(**OPTIONS, tp_sizes=[2], pp_sizes=[1], cp_sizes=[2], pcp_sizes=[2],
                    dcp_sizes=[2], batches=[1], cached_tokens=17, kv_sources=[SOURCE, {"tp": 1}],
                    dsa_fusion_sizes=[1, 4], dsa_fusion_modes=["streaming", "materialized"])
        rows = search(DSA, 8, **opts)
        self.assertEqual(len(rows), 8)
        self.assertEqual({r.execution["reshard"]["source_cards"] for r in rows}, {1, 6})
        self.assertFalse(search(DSA, 8, **opts, max_ttft_ms=.00001))
