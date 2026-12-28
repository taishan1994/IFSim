"""Cross-path contract tests for the end-to-end Planner."""

import unittest
from random import Random
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(
        m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options)
    )


class ScreenedGrid(unittest.TestCase):
    def test_finite_oracle(self):
        rng = Random(121)
        for _ in range(4):
            options = dict(
                device=B,
                prompt=rng.randint(8, 32),
                output=rng.randint(3, 9),
                max_ttft_ms=0.2,
                batches=rng.sample(range(1, 8), 3),
            )
            grid = dict(
                plans=[{}, dict(tp=2)],
                variants=dict(
                    fast={},
                    late=dict(integrated=dict(host=dict(inbound_ms=0.5))),
                    slow=dict(integrated=dict(kernel_us=rng.randint(1, 4))),
                ),
            )

            def search(**patch):
                return s.search(M, 1, **options, certify=dict(grid, **patch))

            def metrics(rows):
                return [
                    (x.plan, x.extensions["certificate"]["variant"], x.output_tps)
                    for x in rows
                ]

            log = []
            a, b = search(), search(screening={}, log=log)
            self.assertEqual(metrics(a), metrics(b))
            self.assertTrue(b[0].extensions["certificate"]["exhaustive"])
            for row in log:
                if row["status"] == "pruned":
                    proof = row["screening"]["proof"]
                    self.assertGreater(proof["lower"], proof["upper"])
                else:
                    self.assertEqual(
                        row["screening"]["decode_positions"], options["output"] - 1
                    )
            self.assertEqual(sum(r["status"] == "pruned" for r in log), 12)

    def test_top_is_not_exhaustive(self):
        log = []
        out = s.search(
            M,
            1,
            batches=[1, 2, 3, 4],
            prompt=16,
            output=8,
            device=B,
            integrated=dict(host=dict(inbound_ms=1)),
            certify=dict(screening=dict(top=1, critical=[2], priority="grid"), log=log),
        )
        c = out[0].extensions["certificate"]
        self.assertEqual(c["evaluations"], 2)
        self.assertEqual(c["coverage"]["pending"], 2)
        self.assertEqual(c["coverage"]["capacity_bounds"]["concurrency"], [2, 4])
        self.assertFalse(c["exhaustive"])
        self.assertEqual(log[1]["screening"]["decode_positions"], 7)
        self.assertEqual(c["coverage"]["capacity_bounds"]["output_tps"][1], 32000)
        self.assertEqual(log[-1]["status"], "pending")
        self.assertFalse(log[-1]["cases"])
        x = s.search(
            M,
            1,
            device=B,
            batches=[1, 2],
            prompt=16,
            output=4,
            refinement=dict(top=1, billing=dict(watts=100)),
        )[0]
        self.assertFalse(x.extensions["refinement"]["exhaustive"])

    def test_reserve_certificate(self):
        log = []
        x = s.search(
            M, 1, device=B, certify=dict(log=log, screening={}, max_peak_bytes=2**30)
        )
        self.assertFalse(x)
        self.assertEqual(log[0]["screening"]["proof"]["lower"], 2**31)

    def test_sweep_and_reversal(self):
        axes = dict(
            sfu_gops=[1, 1000000], bandwidth=[100, 2000, 8000], hit_rate=[0, 0.5, 0.9]
        )
        cfg = dict(
            variants=dict(
                bf16={}, half=dict(quant="fp8", integrated=dict(kernel_us=0.01))
            ),
            sensitivity=axes,
        )
        out = s.search(M, 1, device=B, batches=[1], prompt=16, output=4, certify=cfg)
        self.assertEqual(len(out), 2)
        for row in out:
            c = row.extensions["certificate"]
            r = c["sensitivity"]
            self.assertTrue(r["grid_only"])
            (q,) = [k for k in r["flips"] if k["axis"] == "bandwidth"]
            self.assertEqual(q["bracket"], [100, 2000])
            self.assertEqual(q["wins_above"], c["variant"] == "bf16")
            for k, d in r["axes"].items():
                self.assertEqual(len(d["points"]), len(axes[k]))
                self.assertLess(*d["range"])
                self.assertLessEqual(c["worst"]["output_tps"], d["range"][0])

    def test_acceptance_controls(self):
        variants = dict(
            plain={}, spec=dict(experiment=dict(speculation=dict(k=3, acceptance=0.5)))
        )
        xs = s.search(
            M,
            1,
            device=B,
            prompt=16,
            output=16,
            requests=[s.Request("r", 16, 16)],
            certify=dict(variants=variants, sensitivity=dict(acceptance=[0, 0.5, 1.0])),
        )
        for x in xs:
            c = x.metrics["certificate"]
            controls = c["sensitivity"]["axes"]["acceptance"]
            self.assertEqual(
                controls["range"][0] == controls["range"][1], c["variant"] == "plain"
            )
            self.assertEqual(c["sensitivity"]["flips"][0]["bracket"], [0, 0.5])

    def test_paired_and_parameter_ranges(self):
        t = dict(
            qps=1000,
            arrivals="regular",
            duration_ms=4,
            warmup_ms=0,
            seeds=[2, 3],
            min_samples=1,
        )
        c = s.search(
            M,
            1,
            prompt=16,
            output=4,
            traffic=t,
            integrated=dict(prefix=dict(tokens=16, pages=16)),
            certify=dict(
                uncertainty=dict(draws=10),
                screening={},
                sensitivity=dict(hit_rate=[0, 0.5], arrival_scale=[0.5, 2]),
            ),
        )[0].metrics["certificate"]
        curves = c["sensitivity"]["axes"]
        self.assertEqual(
            curves["hit_rate"]["points"][1]["realized_hit_range"], [0.375, 0.375]
        )
        self.assertEqual(curves["arrival_scale"]["range"], [2000, 8000])
        self.assertEqual(c["uncertainty"]["cases"]["base"]["train"]["estimate"]["n"], 2)
