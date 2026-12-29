import csv
import unittest
from dataclasses import replace
from pathlib import Path

import ifsim as sim

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "models"
QWEN = EXAMPLES / "qwen3.8-27b"
MODEL = sim.Model.from_hf(QWEN)
DEVICE = sim.DEVICES["b200"]
Q = sim.Quantization


class StorageTests(unittest.TestCase):
    def test_layout(self):
        for layout, groups in [("tensor", 1), ("channel", 5), ("group", 15), ("block", 6)]:
            q = Q("int4", layout=layout, group_size=4 if layout in ("group", "block") else None,
                  block_size=3 if layout == "block" else 128, zero_point=True)
            self.assertEqual(q.storage(9, 5), (25, 2*groups, groups))
        self.assertEqual(Q("nvfp4").storage(17, 3), (48, 10, 0))
        self.assertEqual(Q("nvfp4").activation_storage(2, 17), (68, 0))
        self.assertEqual(sim.PRESETS["w4a4"].activation_storage(2, 17), (32, 8))
        self.assertEqual(Q("fp8", scale_bytes=4).storage(8, 5), (40, 20, 0))

    def test_invalid(self):
        for kw in [dict(group_size=0), dict(weight="nvfp4", group_size=32),
                   dict(weight="fp8", zero_point=True), dict(activation="fp8")]:
            with self.assertRaises(ValueError):
                Q(**{"weight": "int4", **kw})
        with self.assertRaises(ValueError):
            sim.predict(MODEL, quant="nvfp4")
        with self.assertRaises(ValueError):
            sim.predict(MODEL, dtype="int4", quant="fp8")
        with self.assertRaises(ValueError):
            sim.predict(MODEL, quant_overrides={"3.gdn_qkv": "int4"})
        with self.assertRaises(ValueError):
            sim.predict(MODEL, kv_group_size=128)

    def test_weight_conversion(self):
        a = sim.quantized_linear(3, 32, 8, "int4")
        b = sim.quantized_linear(3, 32, 8, Q("int4", mode="separate"))
        d = sim.dequantize(32, 8, "int4")
        self.assertEqual(d.hbm_bytes, 128+16+512)
        self.assertEqual(d.auxiliary_ops, 3*256)
        self.assertEqual(b.conversion, d)
        self.assertEqual(b.scratch, 512)
        self.assertEqual(b.gemm.hbm_bytes+d.hbm_bytes-a.gemm.hbm_bytes, 1024)
        self.assertEqual(a.gemm.auxiliary_ops, d.auxiliary_ops)
        self.assertEqual(a.scratch, 0)

    def test_activation_conversion(self):
        a = sim.quantized_linear(2, 16, 4, "nvfp4")
        b = sim.quantized_linear(2, 16, 4, replace(sim.PRESETS["nvfp4"], mode="separate"))
        self.assertEqual(b.conversion, sim.quantize(2, 16, "nvfp4"))
        self.assertEqual(b.scratch, 22)
        self.assertEqual(b.gemm.hbm_bytes+b.conversion.hbm_bytes-a.gemm.hbm_bytes, 44)
        self.assertEqual(a.compute, "nvfp4")
        self.assertEqual(sim.quantized_linear(1, 16, 4, "nvfp4_w4a16").compute, "bf16")

    def test_conversion_rate(self):
        slow = replace(DEVICE, conversion=1)
        r = sim.predict(MODEL, device=slow, quant="int4")
        ideal = sim.predict(MODEL, device=slow, quant=Q("int4", mode="bandwidth"))
        self.assertGreater(r.tpot_ms, ideal.tpot_ms)
        self.assertEqual(r.decode_work["hbm_bytes"], ideal.decode_work["hbm_bytes"])
        self.assertNotIn("auxiliary_ops", ideal.decode_work)


class QuantPlannerTests(unittest.TestCase):
    def test_projection_crossover(self):
        for name in ("int4", "nvfp4"):
            for mode in ("fused", "separate"):
                q = replace(sim.PRESETS[name], mode=mode)
                r = sim.analyze(MODEL, device=DEVICE, quant=q)
                critical = r["critical_projection_rows"]
                for rows in (int(critical), int(critical)+1):
                    gemm = sim.quantized_linear(rows, 5120, 14336, q).gemm
                    hw = DEVICE.hardware(q.compute)
                    dominates = gemm.flops/hw.tensor >= max(gemm.hbm_bytes/hw.hbm,
                                                            gemm.auxiliary_ops/hw.scalar)
                    self.assertEqual(dominates, rows >= critical)

    def test_reference_csv(self):
        with (QWEN / "b200-8192-1024-precision.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 5)
        # Independent 1.2 bandwidth model, before the CSV used the general planner.
        reference_ms = {"BF16": 6.774258303, "FP8": 3.447810261, "INT8": 3.447810261,
                        "INT4": 1.834961056, "NVFP4": 1.990939072}
        for row in rows:
            opts = dict(device=DEVICE, prompt=8192, output=1024, quant=row[0].lower())
            r = sim.predict(MODEL, **opts)
            self.assertAlmostEqual(r.tpot_ms, reference_ms[row[0]])
            self.assertAlmostEqual(r.tpot_ms, float(row[5]))
            self.assertEqual(r.decode_work["matrix_payload_bytes"], float(row[1]))
            self.assertEqual(r.decode_work["matrix_scales_bytes"], float(row[2]))
            mixed = sim.predict(MODEL, quant_overrides={"lm_head": "bf16"}, **opts)
            self.assertAlmostEqual(mixed.tpot_ms, float(row[-1]))

    def test_alias_and_native(self):
        opts = dict(device=DEVICE, output=6, prompt=17)
        a = sim.predict(MODEL, dtype="nvfp4", **opts)
        b = sim.predict(MODEL, quant="nvfp4", exact_decode=True, **opts)
        self.assertAlmostEqual(a.tpot_ms, b.tpot_ms)
        # A short prefill is bandwidth-bound even with a faster tensor core.
        self.assertEqual(sim.predict(MODEL, quant="int8_w8a8", **opts).ttft_ms,
                         sim.predict(MODEL, quant="int8", **opts).ttft_ms)
        opts["prompt"] = 8192
        self.assertLess(sim.predict(MODEL, quant="int8_w8a8", **opts).ttft_ms,
                        sim.predict(MODEL, quant="int8", **opts).ttft_ms)
        with self.assertRaises(ValueError):
            sim.predict(MODEL, quant="int4_w4a4", **opts)

    def test_mixed_pp(self):
        opts = dict(quant="int4", device=DEVICE, quant_overrides={"lm_head": "bf16"})
        p = sim.Plan(pp=2, tp=2)
        ref = sim.predict(MODEL, p, **opts)
        opts["quant_overrides"]["0.gate_up"] = "bf16"
        r = sim.predict(MODEL, p, **opts)
        self.assertEqual(ref.stages[1], r.stages[1])
        self.assertEqual(r.stages[0].weights-ref.stages[0].weights,
                         2*5120*17408-sum(Q("int4").storage(5120, 17408)))
        self.assertEqual(r.stage_parameters, ref.stage_parameters)
        for stage, meta in zip(r.stages, r.stage_storage):
            self.assertEqual(stage.weights, meta["payload"]+meta["scales"]+meta["zeros"])
        self.assertTrue(sim.search(MODEL, 4, batches=[1], **opts))

    def test_kv(self):
        opts = dict(device=DEVICE, dtype="nvfp4", kv_dtype="fp8", prompt=8, output=2)
        a = sim.predict(MODEL, **opts)
        b = sim.predict(MODEL, kv_group_size=128, **opts)
        self.assertEqual(b.peak.cache-a.peak.cache, 512*9)
        self.assertEqual(b.decode_work["kv_scale_bytes"], 512*9)
        self.assertEqual(b.decode_work["hbm_bytes"]-a.decode_work["hbm_bytes"], 512*9)
        self.assertEqual(b.prefill_work["kv_scale_bytes"], 512*8)
        self.assertEqual(sim.analyze(MODEL, kv_group_size=128, **opts)["kv_bytes_per_position"], 33280)

    def test_tied_and_moe(self):
        tied = replace(MODEL, tied=True)
        a = sim.predict(tied, quant="int4")
        b = sim.predict(tied, quant="int4", quant_overrides={"lm_head": "bf16"})
        self.assertEqual(a.peak.weights-b.peak.weights, sum(Q("int4").storage(5120, 248320)))
        m = sim.Model.from_hf(EXAMPLES / "deepseek-v32")
        p = sim.Plan(tp=4, ep=2)
        opts = dict(device=DEVICE, quant="nvfp4", kv_dtype="int8", kv_group_size=128)
        r = sim.predict(m, p, **opts)
        u = sim.predict(m, p, routing="uniform", **opts)
        self.assertEqual(r.peak.weights, u.peak.weights)
        self.assertLess(u.decode_work["matrix_bytes"], r.decode_work["matrix_bytes"])
        self.assertGreater(r.prefill_work["kv_scale_bytes"], 0)

    def test_separate_and_analysis(self):
        q = Q("int4", mode="separate", zero_point=True)
        r = sim.analyze(MODEL, device=DEVICE, quant=q)
        p = r["prediction"]
        self.assertIn("gate_up.dequantize", p["decode_ms"])
        self.assertGreater(p["stage_storage"][0]["zeros"], 0)
        self.assertEqual(p["stage_storage"][0]["scratch"], 2*5120*248320)
        self.assertEqual(r["resident_parameters_by_stage"], [26895998464])
        self.assertAlmostEqual(r["kv_crossover_history"], p["decode_work"]["matrix_bytes"]/65536)
        self.assertAlmostEqual(sum(p["decode_ms"].values()), p["tpot_ms"])
