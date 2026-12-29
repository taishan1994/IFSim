import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from ifsim import (DEVICES, PRESETS, PROFILES, ExecutionProfile, Plan, Model, Request, Scenario,
                   Tile, Work, analyze, gemm_candidates, predict, search, sensitivity)
from ifsim.execution import kernel_cost
from ifsim.schedule import Incompatible

ROOT = Path(__file__).resolve().parents[1]/"examples"/"models"
Q = Model.from_hf(ROOT/"qwen3.8-27b")
GPU = DEVICES["b200"]
HW = GPU.hardware()
PROFILE = PROFILES["b200_sxm"]
OPTS = dict(device=GPU, performance_model="hardware_aware", kernel_details=True)


class ExecutionTests(unittest.TestCase):
    def test_tail_and_wave(self):
        p = ExecutionProfile(2, 10000, 20000, ctas_per_sm=2, tiles=((16, 16, 16),))
        x, = gemm_candidates(33, 17, 17, HW, p)
        self.assertEqual((x["blocks"], x["resident"], x["waves"]), (6, 2, 2))
        self.assertEqual(x["shared_per_cta"], 2*16*32*2)
        self.assertEqual(x["occupancy"], 256/2048)
        self.assertEqual(x["padded_flops"], 2*48*32*32)
        self.assertAlmostEqual(x["tile_fill"], (33*17*17)/(48*32*32))
        self.assertAlmostEqual(x["wave_fill"], .75)
        self.assertAlmostEqual(x["resource_us"]["tensor"], 2*48*32*32/.75/HW.tensor*1e6)
        self.assertEqual(x["us"], max(x["resource_us"].values()))

    def test_bandwidth_and_reuse(self):
        p = ExecutionProfile(4, 10, 100, tiles=(Tile(16, 16, 16),))
        x, = gemm_candidates(32, 16, 48, HW, p)
        a, b, c = 2*32*16, 2*16*48, 2*32*48
        self.assertEqual(x["hbm_bytes"], a+b+c)
        self.assertEqual(x["l2_bytes"], 3*a+2*b+c)
        self.assertEqual(x["smem_bytes"], 2*(3*a+2*b))
        self.assertEqual(x["dominant"], "l2")
        y, = gemm_candidates(32, 16, 48, HW, replace(p, smem_gbs=1),
                             scenario=Scenario(l2_reuse=0))
        self.assertEqual(y["dominant"], "smem")
        self.assertEqual(y["hbm_bytes"], y["l2_bytes"])

    def test_resource_limits(self):
        p = replace(PROFILE, tiles=(Tile(15, 16, 16), Tile(128, 128, 512),
                                    Tile(32, 32, 16, registers=256),
                                    Tile(32, 32, 16, threads=2048)))
        self.assertEqual(gemm_candidates(10, 16, 32, HW, p), [])
        with self.assertRaises(Incompatible):
            predict(Q, execution_profile=p, **OPTS)
        self.assertEqual(search(Q, 1, batches=[1], execution_profile=p, **OPTS), [])
        for value in (0, 1.1, True, float("nan")):
            with self.assertRaises(ValueError):
                Scenario(tensor_efficiency=value)
        with self.assertRaises(ValueError):
            predict(Q, device=DEVICES["a100"], performance_model="hardware_aware")
        with self.assertRaises(ValueError):
            predict(Q, scenario=Scenario())
        with self.assertRaises(ValueError):
            ExecutionProfile(8, 0, 1)
        self.assertEqual(ExecutionProfile(**json.loads(json.dumps(asdict(PROFILE)))), PROFILE)

    def test_grouped_and_quantized(self):
        p = replace(PROFILE, tiles=(Tile(16, 16, 16),))
        x, = gemm_candidates(36, 32, 16, HW, p, active=3, operand_bytes=1)
        self.assertEqual(x["blocks"], 3)
        self.assertEqual(x["padded_flops"], 2*48*32*16)
        self.assertEqual(x["shared_per_cta"], 2*16*32)
        for mode in ("fused", "separate"):
            for quant in ("nvfp4", "fp8", "int4", "int8_w8a8"):
                q = replace(PRESETS[quant], mode=mode)
                r = predict(Q, quant=q, prompt=17, output=3, **OPTS)
                ref = predict(Q, quant=q, prompt=17, output=3, device=GPU)
                self.assertEqual(r.peak, ref.peak)
                self.assertAlmostEqual(r.prefill_work["ideal_local_ms"], ref.ttft_ms)
                self.assertEqual(r.prefill_work["modeled_hbm_bytes"], ref.prefill_work["hbm_bytes"])
                self.assertGreaterEqual(r.ttft_ms+1e-9, ref.ttft_ms)

    def test_sfu_and_non_matrix(self):
        p = replace(PROFILE, sfu_gops=1)
        x = kernel_cost(Work(100, 200, scalar=True, special=(("rsqrt", 1000),)), HW, p, Scenario())
        self.assertEqual(x["dominant"], "sfu")
        self.assertEqual(x["us"], 1)
        self.assertEqual(x["smem_bytes"], 0)
        self.assertEqual(x["l2_bytes"], 200)

    def test_planner_selection(self):
        r = predict(Q, prompt=260, output=4, **OPTS)
        chosen = next(t for t in r.chunk_report[0]["kernels"] if t["op"] == "gate_up")
        candidates = gemm_candidates(260, 5120, 34816, HW, PROFILE)
        self.assertEqual(chosen["us"], min(t["us"] for t in candidates))
        self.assertAlmostEqual(chosen["us"]*64/1000, r.prefill_ms["gate_up"])
        self.assertAlmostEqual(sum(v for k, v in r.prefill_work.items() if k.startswith("bound_")), r.ttft_ms)
        self.assertAlmostEqual(sum(x["weight"] for x in r.execution["decode_samples"]), 1)
        self.assertIsNone(predict(Q, device=GPU).execution)
        self.assertAlmostEqual(predict(Q, device=GPU, prompt=8192).ttft_ms, 204.80535515534368)
        self.assertEqual(analyze(Q, prompt=260, output=4, **OPTS)["prediction"]["ttft_ms"], r.ttft_ms)

    def test_reconcile_sample_weights_and_mixed_rounds(self):
        def elapsed(rows):
            return sum(x["count"]*x["us"] for x in rows)/1000

        for exact in (False, True):
            r = predict(Q, Plan(batch=2), prompt=65, output=9, prefill_chunk_size=32,
                        decode_batch=1, decode_history=100, decode_steps=5, exact_decode=exact,
                        quant="nvfp4", quant_overrides={"gate_up": "int4"}, **OPTS)
            for chunk in r.chunk_report:
                self.assertAlmostEqual(elapsed(chunk["kernels"]), chunk["ms"])
            samples = r.execution["decode_samples"]
            self.assertAlmostEqual(sum(x["weight"]*elapsed(x["kernels"]) for x in samples),
                                   r.tpot_ms)
        r = predict(Q, Plan(batch=2), requests=[Request("a", 4, 4), Request("b", 40, 1)],
                    prefill_chunk_size=16, **OPTS)
        for step in r.timeline:
            self.assertAlmostEqual(elapsed(step["kernels"]), step["ms"])

    def test_schedule_integration(self):
        for model, plan in [(Q, Plan()), (Model.from_hf(ROOT/"deepseek-v32"), Plan(tp=8))]:
            opts = dict(OPTS, prefill_chunk_size=12, quant="nvfp4")
            static = predict(model, plan, prompt=31, output=4, exact_decode=True, **opts)
            dynamic = predict(model, plan, requests=[Request("a", 31, 4)], **opts)
            self.assertAlmostEqual(static.ttft_ms, dynamic.ttft_ms)
            self.assertAlmostEqual(static.tpot_ms, dynamic.tpot_ms)
            self.assertTrue(dynamic.timeline[0]["kernels"])
            self.assertEqual(dynamic.execution["mode"], "hardware_aware")

    def test_scenarios_and_slo(self):
        opts = dict(device=GPU, requests=[Request("a", 20, 3)])
        base = predict(Q, **opts, performance_model="hardware_aware")
        slow = predict(Q, **opts, performance_model="scenario",
                       scenario=dict(hbm_efficiency=.5))
        self.assertGreater(slow.tpot_ms, base.tpot_ms)
        limit = (slow.tpot_ms+base.tpot_ms)/2
        self.assertFalse(search(Q, 1, batches=[1], **opts, performance_model="scenario",
                                scenario=Scenario(hbm_efficiency=.5), target_tpot_ms=limit))
        self.assertTrue(search(Q, 1, batches=[1], **opts, performance_model="hardware_aware",
                               target_tpot_ms=limit))
        rows = sensitivity(Q, Plan(), "hbm_efficiency", [1, .5], **opts)
        self.assertAlmostEqual(rows[1]["tpot_ms"], slow.tpot_ms)
        rows = sensitivity(Q, Plan(), "smem_gbs", [100, 40000], **opts)
        self.assertGreater(rows[0]["ttft_ms"], rows[1]["ttft_ms"])
