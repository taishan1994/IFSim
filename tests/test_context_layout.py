import unittest
from math import ceil

from ifsim import Model, Plan, Topology, predict, search
from ifsim.context_layout import layout, hidden_ms, _parts
from ifsim.schedule import Incompatible

M = Model(128, 1, 8, 4, 16, 256, 256, 4096)


class LayoutTests(unittest.TestCase):
    def test_critical_path(self):
        for n in range(1, 19):
            for p in (2, 3, 4, 8):
                for alg in ("contiguous", "zigzag", "ring"):
                    a = 5
                    data = layout(n, a, p, alg, 3, 4)
                    self.assertEqual(sum(data["rank_pairs"]), n*a+n*(n+1)//2)
                    self.assertEqual(sum(data["step_pairs"]), data["pairs"])
                    if alg == "ring":
                        continue
                    parts = [[a+i for x,y in part for i in range(x,y)]
                             for part in _parts(n,p,alg=="zigzag")]
                    self.assertEqual(sorted(sum(parts, [])), list(range(a,a+n)))
                    rows = parts[data["critical_rank"]]
                    kv = [list(range(j,a,p))+part for j,part in enumerate(parts)]
                    reads = [[sum(k <= q for k in src) for src in kv] for q in rows]
                    ends = [reads[i:i+3][-1] for i in range(0,len(rows),3)]
                    self.assertEqual(data["tile_counts"], (sum(ceil(x/4) for e in ends for x in e),
                                     sum(map(sum,ends)), sum(ceil(x/4) for e in reads for x in e)))

    def test_zigzag(self):
        self.assertEqual(layout(32,0,4,"zigzag")["rank_pairs"], [132]*4)
        self.assertGreater(layout(32,0,4,"contiguous")["imbalance"], 1.5)

    def test_overlap(self):
        self.assertEqual(hidden_ms([1,0,9], 10, 8, 1), 1)
        for topology in (None, Topology(2, 50, 25)):
            args = dict(prompt=128, output=3, topology=topology, cuda=dict(cuda_graph=True))
            a = predict(M, Plan(cp=4), **args)
            b = predict(M, Plan(cp=4), ring_overlap=.75, **args)
            w = b.prefill_work
            self.assertGreater(w["ring_hidden_ms"], 0)
            self.assertAlmostEqual(a.ttft_ms-b.ttft_ms, w["ring_hidden_ms"])
            self.assertAlmostEqual(w["ring_raw_ms"], w["ring_hidden_ms"]+w["ring_exposed_ms"])
            self.assertEqual(a.tpot_ms, b.tpot_ms)

    def test_ulysses(self):
        r = predict(M, Plan(cp=4), cp_algorithm="ulysses", prompt=32, output=2)
        self.assertEqual(r.prefill_work["ulysses_qkv_bytes"], 8*(8+8)*16*2*.75)
        self.assertEqual(r.prefill_work["ulysses_out_bytes"], 8*8*16*2*.75)
        self.assertEqual(r.prefill_work["attention_pairs"], 2*528)
        self.assertNotIn("cp_ring_kv", r.prefill_ms)
        with self.assertRaises(Incompatible):
            predict(M, Plan(cp=8), cp_algorithm="ulysses")

    def test_sweep(self):
        rows = search(M, 4, cp_sizes=[4], batches=[1], cp_algorithms=["zigzag","ulysses"],
                      ring_overlaps=[0, 1])
        self.assertEqual(len(rows), 3)
