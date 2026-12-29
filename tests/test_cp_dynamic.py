import unittest
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, predict, search
from ifsim.schedule import Incompatible

ROOT = Path(__file__).resolve().parents[1]/"examples"/"models"
M = Model.from_hf(ROOT/"qwen3-8b")
TRACE = [Request("a",16,4), Request("b",160,2)]


class DynamicCPTests(unittest.TestCase):
    def test_auto(self):
        r = predict(M, Plan(batch=2, cp=2), device=DEVICES["b200"], requests=TRACE,
                    cp_algorithm="auto", cp_chunk_sizes=[32,64], target_ttft_ms=2000, target_tpot_ms=30,
                    cuda=dict(cuda_graph=True,graph_pool="private"))
        self.assertTrue(r.ttft_slo["met"] and r.tpot_slo["met"])
        self.assertEqual(r.metrics["cp_layout_rounds"], {"ring":2,"ulysses":1,"decode":1})
        for x in r.timeline:
            self.assertAlmostEqual(x["ms"], min(x["cp_candidates_ms"].values()))
            self.assertTrue(all(l["query"] <= x["cp_chunk"]["cap"] for l in x["lanes"]))
        self.assertEqual(sum(x["tokens"] for x in r.timeline),180)
        self.assertEqual(sum(x["cuda"]["pool_growth_bytes"] for x in r.timeline),
                         r.timeline[-1]["cuda"]["pool_bytes"])

    def test_fixed_vs_auto(self):
        opts = dict(requests=[Request("a",64,1)], cuda=dict(cuda_graph=True, capture_us=10,
                                                           graph_pool="private"))
        p = Plan(cp=2)
        x = predict(M, p, cp_algorithm="auto", **opts).timeline[0]
        for a, ms in x["cp_candidates_ms"].items():
            fixed = predict(M,p,cp_algorithm=a,**opts).timeline[0]
            self.assertAlmostEqual(fixed["ms"], ms)
            if a == x["cp_layout"]:
                self.assertEqual(fixed["cuda"]["pool_bytes"], x["cuda"]["pool_bytes"])

    def test_hybrid_and_deadline(self):
        m = Model.from_hf(ROOT/"qwen3.8-27b")
        rows = search(m,2,cp_sizes=[2],batches=[1],cp_algorithms=["auto"],
                      requests=[Request("long",8192,2)], cp_chunk_sizes=[4096,8192])
        self.assertEqual(rows[0].timeline[0]["cp_layout"], "handoff")
        self.assertEqual(search(M,2,cp_sizes=[2],batches=[2],cp_algorithms=["auto"],
                         cp_chunk_sizes=[32,64], requests=TRACE,target_ttft_ms=.0001), [])

    def test_boundaries(self):
        with self.assertRaises(Incompatible):
            predict(M, Plan(cp=2), cp_algorithm="auto")
        with self.assertRaises(ValueError):
            predict(M, Plan(cp=2), requests=TRACE, cp_chunk_sizes=[0])
        r = predict(M, Plan(cp=2), requests=TRACE, prefill_chunk_size=16,
                    cp_algorithm="auto", ring_overlap=.5, cp_chunk_sizes=[32,64])
        self.assertEqual(r.metrics["cp_chunk_sizes"], [16])
        self.assertTrue(all("ulysses" not in x["cp_candidates_ms"] for x in r.timeline))
