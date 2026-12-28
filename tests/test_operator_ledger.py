"""Cross-path contract tests for the end-to-end Planner."""

import unittest
from dataclasses import replace
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


from pathlib import Path

Q = replace(s.Model.from_hf(Path(__file__).parents[1] / "examples/qwen3.8-27b"),
            layers=2, layer_types=("linear_attention", "full_attention"))


class HybridSteps(unittest.TestCase):
    def test_padded_math_and_state(self):
        from ifsim.operators.substeps import delta
        for c in (32, 64, 128):
            for tail in (0, 1, c-1):
                row = delta(2, c+tail, 3, 8, 16, c)
                def per(k):
                    return 4*k*k*8 + 2*k*k*16 + k*(k-1)*24 + 6*k*8*16
                self.assertEqual(row["logical_flops"], 6*(per(c)+per(tail)))
                self.assertEqual(row["state_bytes"], 2*3*8*16*4)
                self.assertEqual(sum(v for _, v in row["parts"]), 6*(1+bool(tail))*per(c))
                self.assertEqual(row["padding_flops"], 6*(per(c)-per(tail)) if tail else 0)

    def test_physical_boundaries_and_first_decode(self):
        def price(chunk, rate):
            return run(Q, prompt=65, output=2, prefill_chunk_size=chunk,
                       integrated=dict(trace=True, operators=dict(solve_gops=rate, sfu_gops=120,
                                                                  barrier_ns=2, reduction_ns=3)),
                       theory=dict(verification=dict(strict=True)))
        a, b, c = price(65, 500), price(32, 500), price(65, 5)
        self.assertGreater(c.ttft_ms, a.ttft_ms)
        self.assertAlmostEqual(c.tpot_ms, a.tpot_ms)
        self.assertEqual(a.peak.cache, b.peak.cache)
        def delta_steps(r):
            return [x["operator"] for t in r.execution["integrated_trace"]
                    for x in t["kernels"] if x["name"] == "delta_chunk"]
        self.assertEqual([r["initial"] for r in delta_steps(b)], [False, True, True])
        self.assertGreater(sum(r["padding_flops"] for r in delta_steps(b)), delta_steps(a)[0]["padding_flops"])
        self.assertEqual(sum(r["rows"] for r in delta_steps(b)), 65)
        kernels = a.execution["integrated_trace"]
        dec = next(x for x in kernels[-1]["kernels"] if x["name"] == "delta_step")
        self.assertEqual(sum(op.get("flops", 0) for op in dec["substeps"]), 7*48*128*128)
        kinds = {op["kind"] for x in kernels[0]["kernels"] for op in x.get("substeps", [])}
        self.assertTrue({"triangular_solve", "softmax", "rope", "sum_squares", "special"} <= kinds)

    def test_first_decode_special_rate(self):
        def price(rate):
            return run(Q, prompt=65, output=2, integrated=dict(operators=dict(sfu_gops=rate)))
        self.assertGreater(price(.1).tpot_ms, price(100).tpot_ms)
