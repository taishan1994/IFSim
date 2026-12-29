"""Cross-path contract tests for the end-to-end Planner."""

import unittest
from dataclasses import replace
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options))


from pathlib import Path

Q = replace(s.Model.from_hf(Path(__file__).parents[1] / "examples/models/qwen3.8-27b"),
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


class AddressRuns(unittest.TestCase):
    def test_one_shard_quantization_and_spill(self):
        base = run(integrated=True, quant="bf16")
        exact = run(integrated=dict(access=True), quant="bf16")
        self.assertEqual((exact.ttft_ms, exact.tpot_ms), (base.ttft_ms, base.tpot_ms))
        a = run(integrated=dict(access=dict(accumulator_splits=2), trace=True),
                quant=dict(weight="int4", mode="separate", zero_point=True),
                theory=dict(verification=dict(strict=True)))
        first = a.execution["integrated_trace"][0]["kernels"]
        pre = next(x for x in first if x["name"] == "qkv.dequantize")
        gemm = next(x for x in first if x["name"] == "qkv")
        self.assertEqual([x["region"] for x in pre["accesses"]], ["weight","scale","zero","expanded_weight"])
        self.assertEqual(gemm["accesses"][0]["region"], "expanded_weight")
        self.assertEqual(gemm["accesses"][-1]["logical"], 2 * 4 * 16 * 192)
        b = run(integrated=dict(access=dict(accumulator_splits=2)), quant="bf16")
        self.assertGreater(b.peak.total, base.peak.total)
        self.assertGreater(b.ttft_ms, base.ttft_ms)

    def test_fragmented_pages(self):
        def price(pages):
            return run(output=2, block=4, attention_backend="paged",
                       integrated=dict(trace=True, access=dict(page_map=pages), transactions=dict(sector=1024)))
        a,b = price([]), price(list(range(0,18,2)))
        self.assertGreater(b.tpot_ms, a.tpot_ms)
        k = next(x for x in b.execution["integrated_trace"][-1]["kernels"] if x["name"]=="attention")
        self.assertEqual(k["kv_runs"], [(0,4), (8,12), (16,20), (24,28)])
        self.assertEqual(k["accesses"][1]["issued"], 4096)
        with self.assertRaisesRegex(ValueError, "page_map"):
            price([0])

    def test_chain_matches_dense(self):
        def price(kernel):
            return run(requests=[s.Request("a", 32, 6)], integrated=dict(access=True, trace=True),
                       experiment=dict(speculation=dict(k=2, tree=[1,1], acceptance=1, verify_kernel=kernel)))
        a,b = price("dense"),price("sparse")
        self.assertEqual(a.elapsed_ms,b.elapsed_ms)

    def test_split_pair_and_full_selection(self):
        from ifsim.operators.sparse import positions
        from ifsim.operators.access import page_runs
        full = positions(17, 17, 17, "striped", 3)
        self.assertEqual(page_runs(full, 4, ()), [(0,17)])
        r = run(prompt=129, output=2, block=16, attention_backend="split_kv",
                integrated=dict(trace=True, access=True))
        kernels = r.execution["integrated_trace"][-1]["kernels"]
        partials = [v["logical"] for x in kernels if x["layer"] == 0
                    for v in x.get("accesses", []) if v["region"].startswith("partial_")]
        self.assertEqual(partials, [8 * 3 * (16+2) * 4] * 2)


class RouteLedger(unittest.TestCase):
    T = replace(M, experts=8, top=2, expert_dim=256)
    def evaluate(self, routes, **kw):
        config = dict(trace=True, routing=routes, required=["routing"],
                      transactions=dict(state="cold", l2_bytes=4*2**20))
        return run(self.T, plan=s.Plan(ep=2), integrated=config, moe=dict(chunks=kw.pop("chunks",1)),
                   theory=dict(verification=dict(strict=True)), **kw)

    def test_assignments_and_dynamic_parity(self):
        for mode in ("drop","reroute"):
            routes = dict(routes=[[list(range(8))]]*2, overflow=mode, replicas=[[0,1]])
            a = self.evaluate(routes, output=1, chunks=3, quant="nvfp4")
            b = self.evaluate(routes, requests=[s.Request("a",16,1), s.Request("b",16,1)],
                              output=1, chunks=3, quant="nvfp4")
            self.assertAlmostEqual(a.ttft_ms, b.ttft_ms)
            for report in (a.extensions["routing"], b.metrics["routing"]):
                self.assertEqual(report["assignments"], 128)
                self.assertEqual(report["dropped"], 80 if mode=="drop" else 0)
                for row in report["blocks"]:
                    self.assertEqual(sum(row["expert_rows"]), sum(row["rank_rows"]))
                    self.assertEqual(sum(map(sum,row["flow"])), row["accepted"])
                    self.assertEqual(row["assignments"], row["accepted"]+row["dropped"])
                    self.assertEqual(row["precision"], ("nvfp4","nvfp4"))

    def test_actual_traffic_and_identities(self):
        local = [[[0,1]], [[4,5]]]
        cross = local[::-1]
        a = self.evaluate(dict(routes=local, capacity_factor=8), output=2)
        b = self.evaluate(dict(routes=cross, capacity_factor=8), output=2)
        self.assertEqual(a.prefill_work["moe_wire_bytes"], 0)
        self.assertGreater(b.prefill_work["moe_wire_bytes"], 0)
        c = self.evaluate(dict(routes=local, capacity_factor=8, patterns=[
            dict(layer=0, phase="decode", step=0, routes=[[[2,3]], [[6,7]]])]), output=2)
        self.assertLess(c.decode_work["integrated_weight_hits"], a.decode_work["integrated_weight_hits"])
        self.assertGreater(c.tpot_ms, a.tpot_ms)
        self.assertGreater(b.ttft_ms, a.ttft_ms)
