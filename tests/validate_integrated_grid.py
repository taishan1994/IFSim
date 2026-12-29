"""Optional cross-product regression. Run this file separately from the fast suite."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import unittest

import ifsim as s
from test_context_composition import BOTH, OPTS, MLA, DSA, M


class IntegratedMatrix(unittest.TestCase):
    def exercise(self, device, expected):
        root = Path(__file__).resolve().parents[1] / "examples" / "models"
        models = dict(
            dense=M,
            mla=MLA,
            dsa=DSA,
            moe=replace(M, experts=8, top=2, expert_dim=256),
            hybrid=s.Model.from_hf(root / "qwen3.8-27b"),
            sparse=s.Model.from_hf(root / "deepseek-v32"),
        )
        policy = dict(
            trace=True,
            transactions=dict(
                warm_weights=True, l2_bytes=20_000_000, row_padding=4, offset=6
            ),
            fusion=dict(convert=True, recompute=True),
        )
        accepted = rejected = 0
        for name, m in models.items():
            large = name in ("hybrid", "sparse")
            plans = (
                [s.Plan(), s.Plan(tp=2, pp=2)]
                if large
                else [s.Plan(), s.Plan(tp=2), BOTH]
            )
            for quant, mode, p in product(
                ("bf16", "nvfp4", "fp8", "int4", "int8"),
                ("ideal", "hardware_aware"),
                plans,
            ):
                opts = dict(
                    plan=p,
                    device=s.DEVICES[device],
                    quant=quant,
                    performance_model=mode,
                    exact_decode=True,
                    **(dict(prompt=16, output=2) if large else OPTS),
                )
                if name == "moe":
                    opts["moe"] = dict(chunks=2)
                with self.subTest(
                    model=name, device=device, quant=quant, mode=mode, plan=p
                ):
                    if (p == BOTH and name in ("dense", "moe")) or (
                        device == "h100" and quant == "nvfp4"
                    ):
                        for enabled in (False, True):
                            with self.assertRaisesRegex(
                                ValueError,
                                "DCP must divide|Unsupported compute precision: nvfp4",
                            ):
                                s.predict(m, **opts, integrated=enabled)
                        rejected += 1
                        continue
                    s.predict(
                        m,
                        **opts,
                        integrated=policy,
                        theory=dict(verification=dict(strict=True)),
                    )
                    compact = s.predict(m, **opts, integrated=True)
                    trace = s.predict(m, **opts, integrated=dict(contract=True))
                    self.assertEqual(trace.extensions["contract"]["external_commits"], 0)
                    self.assertIn("contract", trace.pricing["applied"])
                    for key in ("ttft_ms", "tpot_ms", "output_tps"):
                        a, b = getattr(compact, key), getattr(trace, key)
                        self.assertAlmostEqual(a, b, delta=max(1e-12, 1e-9 * a))
                    self.assertEqual(compact.peak, trace.peak)
                    accepted += 1
        self.assertEqual((accepted, rejected), (expected, 160 - expected))

    def test_h100(self):
        self.exercise("h100", 112)

    def test_b200(self):
        self.exercise("b200", 140)


if __name__ == "__main__":
    unittest.main()
