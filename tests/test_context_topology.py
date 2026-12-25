import unittest

from ifsim import Plan, Model, Topology, predict, search
from ifsim.moe import exchange

M = Model(128, 2, 8, 2, 16, 256, 256, 4096)
T = Topology(4, 100, 50)


class ContextTopology(unittest.TestCase):
    def test_placement(self):
        rows = search(M, 8, topology=T, rank_orders=["tp_first","cp_first"], tp_sizes=[2],
                      pp_sizes=[1], cp_sizes=[4], batches=[1], ring_overlap=.5)
        a,b = sorted(rows, key=lambda r:r.execution["context"]["cp_stride"], reverse=True)
        self.assertGreater(a.prefill_ms["cp_ring_kv.inter"], 0)
        self.assertEqual(a.prefill_ms["attention_reduce.inter"], 0)
        self.assertEqual(b.prefill_ms["cp_ring_kv.inter"], 0)
        self.assertGreater(b.prefill_ms["attention_reduce.inter"], 0)
        for r in rows:
            self.assertEqual(r.plan.cards, 8)
            self.assertAlmostEqual(r.prefill_work["ring_exposed_ms"],
                                   r.prefill_ms["cp_ring_kv.inter"]+r.prefill_ms["cp_ring_kv.intra"])

    def test_dcp_and_ep(self):
        p = Plan(cp=4,tp=4,dcp=2)
        self.assertEqual(T.traffic(p,"dcp_query_gather",1,1),(1,0))
        self.assertEqual(Topology(4,100,50,"cp_first").traffic(p,"dcp_query_gather",1,1),(0,1))
        self.assertEqual(exchange([[0,2],[3,0]],Plan(ep=2,cp=4),T),(0,3))

    def test_filters(self):
        self.assertEqual(search(M, 8, tp_sizes=[3]), [])
        with self.assertRaises(ValueError):
            search(M, 8, rank_orders=["cp_first"])
        with self.assertRaises(ValueError):
            Topology(4,100,50,"unknown")
