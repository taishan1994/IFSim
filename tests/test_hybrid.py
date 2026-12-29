import unittest
from dataclasses import replace
from pathlib import Path

import ifsim as sim
from ifsim.blocks import swiglu
from ifsim.planner import Incompatible

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "models"
MODEL = sim.Model.from_hf(EXAMPLES / "qwen3.8-27b")


class KernelTests(unittest.TestCase):
    def test_norm(self):
        self.assertEqual(sim.rmsnorm(1, 5120).flops, 20481)
        self.assertEqual(sim.l2norm(1, 128).flops, 384)
        self.assertEqual(sim.fused_add_rmsnorm(1, 5120).hbm_bytes, 40960)
        self.assertEqual(sim.gated_rmsnorm(48, 128).hbm_bytes, 36864)
        self.assertEqual(sim.rmsnorm(2, 8).special, (("rsqrt", 2),))

    def test_activations(self):
        self.assertEqual(sim.activation(12).flops, 12)
        self.assertEqual(sim.silu_and_mul(12).flops, 24)
        self.assertEqual(sim.sigmoid_and_mul(12).hbm_bytes, 72)
        self.assertEqual(sim.softmax(2, 8).flops, 46)
        self.assertEqual(dict(sim.gdn_gate(2, 48).special)["softplus"], 96)
        fused, split = (list(swiglu(1, 5120, 17408, detailed=True, fused=f))
                        for f in (True, False))
        self.assertEqual(sum(o.work.flops for o in fused), sum(o.work.flops for o in split))
        self.assertEqual(sum(o.work.hbm_bytes for o in split) -
                         sum(o.work.hbm_bytes for o in fused), 68*1024)

    def test_position(self):
        r = sim.rope(1, 28, 256, 64)
        self.assertEqual(r.flops, 5376)
        f = sim.fused_qk_norm_rope(1, 28, 256, 64)
        self.assertEqual(f.flops, r.flops+sim.rmsnorm(28, 256).flops)
        with self.assertRaises(ValueError):
            sim.rope(1, 2, 32, 3)

    def test_delta_shapes(self):
        self.assertEqual(sim.causal_conv1d(1, 1, 10240, 4, slots=3).state_bytes, 61440)
        self.assertEqual(sim.recurrent_gated_delta_rule(1, 48, 128, 128).flops, 5505024)
        # C=2, K=V=1: 24 intra, 4 solve, 12 inter, two padded chunks
        work = sim.chunk_gated_delta_rule(1, 3, 1, 1, 1, chunk=2)
        self.assertEqual(work.flops, 80)
        self.assertEqual(work.state_bytes, 4)
        with self.assertRaises(ValueError):
            sim.recurrent_gated_delta_rule(1, 3, 2, 2, key_heads=2)

    def test_optional_accounting(self):
        self.assertEqual(sim.embedding(4, 8).hbm_bytes, 64)
        self.assertEqual(sim.embedding(4, 8, unique=3, index_width=4, output_width=2).hbm_bytes, 128)
        self.assertEqual(sim.attention(1, 2, 1, 1, 1, prefix=3).flops, 36)
        self.assertEqual(sim.attention(1, 2, 1, 1, 1, prefix=3, window=2).flops, 16)
        self.assertEqual(sim.reduction(2, 4, kind="sum_squares").flops, 14)
        self.assertEqual(sim.topk(1, 5, 2, algorithm="repeated_max").special, (("compare", 7),))


class PlannerTests(unittest.TestCase):
    def test_reference(self):
        r = sim.analyze(MODEL, prompt=32, output=2)
        self.assertEqual(r["parameters"]["total"], 26895998464)
        self.assertIn("dense.gate_up", r["parameters"]["by_module"])
        self.assertEqual(r["gdn_state_bytes"], 147.75*2**20)
        self.assertEqual(r["kv_bytes_per_position"], 65536)
        self.assertEqual(r["kv_crossover_history"], 781920)
        self.assertEqual(r["prediction"]["decode_work"]["delta_step.flops"], 48*5505024)
        self.assertEqual(r["prediction"]["stages"][0]["weights"], 2*26895998464)

    def test_placement(self):
        p = sim.Plan(pp=3, tp=4, batch=2)
        r = sim.predict(MODEL, p, prompt=32, output=4, block=4, prefix=8)
        for stage, (g, a) in zip(r.stages, [(17, 5), (16, 5), (15, 6)]):
            self.assertEqual(stage.cache, g*2*3227648/4 + a*64*1024)
        self.assertAlmostEqual(r.tpot_ms, sim.predict(MODEL, p, prompt=32, output=4,
                                                    exact_decode=True).tpot_ms)

    def test_logits(self):
        opts = dict(prompt=128, output=2)
        r = sim.predict(MODEL, **opts)
        all_rows = sim.predict(MODEL, logits_to_keep=0, **opts)
        self.assertEqual(all_rows.prefill_work["lm_head.flops"], 128*r.prefill_work["lm_head.flops"])
        self.assertEqual(r.decode_work, all_rows.decode_work)
        self.assertGreater(all_rows.peak.activation, r.peak.activation)
        with self.assertRaises(ValueError):
            sim.predict(MODEL, logits_to_keep=129, **opts)

    def test_distributed(self):
        topology = sim.Topology(2, 100, 50)
        r = sim.predict(MODEL, sim.Plan(tp=4), topology=topology, gather_logits=True)
        self.assertGreater(r.decode_work["inter_bytes"], 0)
        self.assertIn("logits_gather.inter", r.decode_ms)
        self.assertTrue(sim.search(MODEL, 4, batches=[1], topology=topology))
        with self.assertRaises(Incompatible):
            sim.predict(MODEL, sim.Plan(tp=3))
        with self.assertRaises(ValueError):
            replace(MODEL, layer_types=("full_attention",))

    def test_precision_and_prefix(self):
        plan = sim.Plan(batch=2)
        r = sim.predict(MODEL, plan, prompt=32, output=1, prefix=16, kv_dtype="fp8")
        self.assertIsNone(r.tpot_ms)
        self.assertEqual(r.peak.cache, 2*147.75*2**20 + (2*32-16)*32768)
        self.assertEqual(r.prefill_work["conv1d.state_bytes"], 2*48*81920)
        with self.assertRaises(ValueError):
            list(sim.gdn(MODEL, sim.Plan(tp=3), 32))

    def test_legacy(self):
        for name, tp, batch, dtype, expected in [
                ("qwen3-8b", 2, 4, "bf16", 1628.4),
                ("deepseek-v32", 8, 1, "int4", 856.8)]:
            m = sim.Model.from_hf(EXAMPLES / name)
            r = sim.predict(m, sim.Plan(tp=tp, batch=batch), dtype=dtype)
            self.assertEqual(round(r.output_tps, 1), expected)
