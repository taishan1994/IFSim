import unittest
from math import ceil, exp
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, Topology, analyze, predict, search, sensitivity
from ifsim.context import stripe, tile_counts
from ifsim.schedule import Incompatible

M = Model(128, 1, 8, 2, 16, 256, 256, 4096)
ROOT = Path(__file__).resolve().parents[1]
ROW = 2*2*16*2


class ContextTests(unittest.TestCase):
    def test_axes(self):
        p = Plan(4, 2, 3, 1, 5, cp=2, pcp=3, dcp=2)
        self.assertEqual((p.cards, p.requests, p.prefill_ranks, p.kv_ranks), (144, 15, 6, 4))
        self.assertEqual(predict(M), predict(M, Plan(cp=1, pcp=1, dcp=1)))
        with self.assertRaises(ValueError):
            Plan(cp=0)

    def test_stripes_against_enumeration(self):
        for n in range(1, 23):
            for past in (0, 1, 5, 17):
                for degree in range(1, 8):
                    ranks = [list(range(past+i+1, past+n+1, degree)) for i in range(degree)]
                    last = max(ranks, key=sum)
                    self.assertEqual(stripe(n, past, degree), (len(last), sum(last)))
                    def blocks(v):
                        return sum(ceil(len(range(i, v, degree))/4) for i in range(degree))
                    ends = [max(last[i:i+3]) for i in range(0, len(last), 3)]
                    self.assertEqual(tile_counts(n, past, degree, 3, 4),
                                     (sum(map(blocks, ends)), sum(ends), sum(map(blocks, last))))

    def test_ring_causality_and_dense_sharding(self):
        r = predict(M, Plan(cp=4), prompt=11, output=2, kernel_details=True)
        w = r.prefill_work
        self.assertEqual(w["attention_pairs"], (3+7+11)*8)
        self.assertEqual(w["cp_ring_kv_bytes"], 3*3*ROW)
        self.assertEqual(w["attention_ring_steps"], 3)
        self.assertEqual(w["gate_up.flops"], 2*3*128*512)
        self.assertEqual(r.peak.cache, 3*ROW)
        self.assertAlmostEqual(r.ttft_ms, sum(r.prefill_ms.values()))
        self.assertAlmostEqual(r.tpot_ms, sum(r.decode_ms.values()))

    def test_pcp_has_no_decode_collective(self):
        p = predict(M, Plan(pcp=4), prompt=16, output=4)
        b = predict(M, prompt=16, output=4)
        self.assertEqual(p.peak.cache, b.peak.cache)
        self.assertNotIn("cp_softmax_merge", p.decode_ms)
        self.assertEqual(p.decode_work["history_read_bytes"], b.decode_work["history_read_bytes"])
        self.assertIn("cp_ring_kv", p.prefill_ms)

    def test_dcp_reuses_kv_copies(self):
        p = Plan(tp=4, dcp=2)
        r = predict(M, p, prompt=15, output=2)
        self.assertEqual(r.plan.cards, 4)
        self.assertEqual(r.peak.cache, 8*ROW//2)
        self.assertEqual(r.decode_work["dcp_query_gather_bytes"], 2*2*16)
        self.assertEqual(r.decode_work["dcp_partial_gather_bytes"], 4*4*18)
        self.assertEqual(r.decode_work["attention_pairs"], 4*8)
        self.assertNotIn("cp_ring_kv", r.prefill_ms)
        with self.assertRaisesRegex(Incompatible, "replication"):
            predict(M, Plan(tp=2, dcp=2))

    def test_two_gathers_one_merge(self):
        p = Plan(tp=4, cp=3, dcp=2)
        r = predict(M, p, prompt=35, output=2)
        w = r.decode_work
        state = 4*4*18
        self.assertEqual(w["dcp_partial_gather_bytes"]+w["cp_partial_gather_bytes"], 5*state)
        self.assertEqual(w["cp_softmax_merge.hbm_bytes"], 6*state+2*4*16)
        self.assertEqual(w["cp_softmax_merge.exp"], 6*4)
        self.assertEqual(w["cp_softmax_merge.reciprocal"], 4)
        self.assertEqual(r.peak.cache, 6*ROW//2)

    def test_stable_merge_identity(self):
        logits = [1000., 1001., -1200., 999., 1002.]
        parts = []
        for j in range(3):
            ids = range(j, len(logits), 3)
            peak = max(logits[i] for i in ids)
            parts.append((peak, sum(exp(logits[i]-peak) for i in ids),
                          sum(i*exp(logits[i]-peak) for i in ids)))
        peak = max(x[0] for x in parts)
        den = sum(exp(a-peak)*b for a, b, _ in parts)
        num = sum(exp(a-peak)*c for a, _, c in parts)
        weights = [exp(x-max(logits)) for x in logits]
        self.assertAlmostEqual(num/den, sum(i*w for i, w in enumerate(weights))/sum(weights))

    def test_pages_scales_prefix(self):
        r = predict(M, Plan(cp=2, batch=3), prompt=16, output=2, block=4, prefix=8,
                    attention_backend="paged", kv_dtype="int8", kv_group_size=8)
        self.assertEqual(r.peak.cache, (3*3-2)*4*2*2*(16+4)+9*4)
        self.assertEqual(r.decode_work["history_read_bytes"], 3*8*2*2*(16+4))
        self.assertGreater(r.decode_work["kv_scale_bytes"], 0)

    def test_topology(self):
        p = Plan(cp=4)
        r = predict(M, p, topology=Topology(2, 50, 25), prompt=16, output=2)
        self.assertEqual(r.prefill_work["inter_bytes"], 3*4*ROW)
        self.assertAlmostEqual(r.prefill_ms["cp_ring_kv.inter"], 1000*3*4*ROW/25e9)
        self.assertGreater(r.decode_ms["cp_partial_gather.inter"], 0)
        self.assertGreater(r.decode_ms["cp_partial_gather.intra"], 0)

    def test_chunked_and_mixed(self):
        r = predict(M, Plan(tp=4, cp=2, dcp=2), prompt=11, output=3,
                    prefill_chunk_size=6, decode_batch=1, decode_history=10)
        a, b = r.chunk_report
        self.assertNotIn("dcp_history_gather", a["ops_ms"])
        self.assertIn("dcp_history_gather", b["ops_ms"])
        self.assertIn("cp_softmax_merge", a["ops_ms"])
        self.assertEqual(b["tokens"], 6)
        self.assertEqual(b["attention"]["attention_pairs"], (7+9+11)*2+3*4)

    def test_replay_pages_and_graph(self):
        r = predict(M, Plan(cp=2), requests=[Request("x", 9, 2)], block=4,
                    max_cache_pages=2, cuda=dict(cuda_graph=True, graph_pool="private"),
                    prefill_chunk_size=5)
        self.assertEqual(r.timeline[-1]["pages"], 2)
        self.assertEqual(r.timeline[-1]["peak_stage"]["cache"], 8*ROW)
        self.assertIn("cp_softmax_merge", r.timeline[-1]["ops_ms"])
        self.assertGreater(r.timeline[-1]["cuda"]["pool_bytes"], 0)

    def test_qwen_recurrence_stays_local(self):
        m = Model.from_hf(ROOT/"examples/models/qwen3.8-27b")
        r = predict(m, Plan(cp=2), prompt=32, output=2)
        base = predict(m, prompt=32, output=2)
        self.assertEqual(base.prefill_ms["delta_chunk"], r.prefill_ms["delta_chunk"])
        self.assertEqual(base.peak.cache-r.peak.cache, 16*(m.layers-m.gdn_layers)*4*m.kv_heads*m.dim)
        self.assertIn("cp_output_gather", r.prefill_ms)

    def test_search_and_analysis(self):
        rows = search(M, 4, batches=[1], cp_sizes=[1, 2], pcp_sizes=[1, 2], dcp_sizes=[1, 2],
                      prompt=32, output=3, dp_sizes=[1])
        self.assertEqual({r.plan.cards for r in rows}, {4})
        self.assertIn(Plan(tp=4, dcp=2), [r.plan for r in rows])
        self.assertIn(Plan(cp=2, pcp=2), [r.plan for r in rows])
        self.assertEqual(analyze(M, Plan(cp=2))["kv_bytes_per_position"], ROW//2)
        self.assertEqual([x["cards"] for x in sensitivity(M, Plan(), "cp", [1, 2])], [1, 2])
        with self.assertRaises(ValueError):
            search(M, 2, cp_sizes=[])

    def test_incompatible(self):
        with self.assertRaises(Incompatible):
            predict(M, Plan(pcp=2), sliding_window=5)
        with self.assertRaises(Incompatible):
            predict(M, Plan(cp=2, dcp=2), attention_backend="split_kv")
        self.assertEqual(search(M, 2, dcp_sizes=[2]), [])

    def test_flash_ctas(self):
        r = predict(M, Plan(cp=2), device=DEVICES["b200"], prompt=128, output=8,
                    attention_backend="flash", cuda=dict(cta_schedule=True), kernel_details=True)
        op = next(k for k in r.chunk_report[0]["kernels"] if k["op"] == "attention")
        self.assertEqual(op["cta"]["blocks"], 8)
        self.assertEqual(op["attention"]["local_query"], 64)
        self.assertEqual(op["attention"]["kv_tiles"], 16)
