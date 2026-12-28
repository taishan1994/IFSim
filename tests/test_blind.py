"""Cross-path contract tests for the end-to-end Planner."""

import unittest
import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(
        m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options)
    )


traffic = dict(
    qps=2000, duration_ms=10, warmup_ms=0, arrivals="poisson", min_samples=1, seeds=[1]
)
cfg = dict(
    variants=dict(base={}, late=dict(integrated=dict(host=dict(outbound_ms=0.1)))),
    blind=dict(seeds=[2, 3], draws=30, reference="late", windows_ms=[20]),
)


def play(cfg=cfg, traffic=traffic, **kw):
    return s.search(
        M,
        1,
        traffic=traffic,
        certify=cfg,
        **dict(dict(prompt=16, output=4, batches=[1], device=B), **kw),
    )


class FrozenSelection(unittest.TestCase):
    def test_pressure_vs_unseen(self):
        simple = dict(blind=dict(seeds=[2, 3], draws=20))
        a = play(simple)[0].metrics["certificate"]
        b = play(dict(simple, blind=dict(seeds=[4], draws=20)))[0].metrics[
            "certificate"
        ]
        c = play(dict(stress_seeds=[2, 3]))[0].metrics["certificate"]
        legacy = play({}, holdout_seeds=[2, 3])[0].metrics["certificate"]
        self.assertEqual(a["worst"], b["worst"])
        self.assertEqual(a["blind"]["frozen"], b["blind"]["frozen"])
        self.assertEqual(c["worst"], legacy["worst"])
        self.assertEqual(c["worst"]["output_tps"], 6000)
        self.assertEqual(b["worst"]["output_tps"], 8800)
        self.assertEqual(
            b["blind"]["cases"]["base"]["windows"][0]["evidence"], "insufficient_seeds"
        )
        self.assertEqual(c["seed_groups"], dict(selection=[1], stress=[2, 3]))
        self.assertEqual(len(a["cases"]["base"]), 1)
        summary = a["blind"]["cases"]["base"]["windows"][0]
        self.assertEqual(
            [r["output_tps"] for r in summary["trajectories"]], [6000, 7600]
        )
        self.assertEqual(summary["evidence"], "insufficient_samples")
        self.assertEqual(summary["estimate"]["metrics"]["output_tps"]["mean"], 6800)

    def test_freeze_then_measure(self):
        t = dict(traffic, duration_ms=3, qps=1000, arrivals="regular")

        def ranked(ids):
            return play(
                dict(
                    cfg, blind=dict(seeds=ids, draws=20, reference="late", min_tail=2)
                ),
                traffic=t,
                objective="latency",
                batches=[1, 2],
            )

        a, b = ranked([2, 3]), ranked([13, 14])

        def key(row):
            c = row.metrics["certificate"]
            return c["variant"], c["plan"], c["worst"], c["pareto"]

        self.assertEqual(list(map(key, a)), list(map(key, b)))
        self.assertEqual(sum("blind" in x.metrics["certificate"] for x in a), 1)
        c = a[0].metrics["certificate"]["blind"]
        self.assertEqual(c["evaluations"], 4)
        t = c["cases"]["base"]["windows"][0]
        self.assertEqual(t["evidence"], "estimated")
        self.assertAlmostEqual(t["delta"]["metrics"]["ttft_ms"]["low"], -0.1)
        self.assertEqual(t["estimate"]["n"], 2)

    def test_blind_failure_keeps_the_winner(self):
        # Seed 1 yields 22 arrivals. Seed 2 only yields 15.
        x = play(dict(blind=dict(seeds=[2])), traffic=dict(traffic, min_samples=20))[0]
        c = x.metrics["certificate"]
        self.assertEqual(c["status"], "accepted")
        self.assertFalse(c["blind"]["passed"])
        self.assertEqual(c["reasons"], [])
        rows = c["blind"]["cases"]["base"]["windows"][0]["trajectories"]
        self.assertIn("insufficient_window", rows[0]["failures"])

    def test_windows(self):
        from ifsim.validation.blind import diagnostics, classify

        for rate, u, arr, expected in [
            (2000, 20, "regular", "persistent_growth"),
            (800, 10, "burst", "transient_growth"),
        ]:
            rows = []
            for span in (3, 10, 20):
                t = dict(
                    traffic,
                    qps=rate,
                    arrivals=arr,
                    duration_ms=span,
                    burst_multiplier=20,
                    burst_period_ms=12,
                )
                r = run(traffic=t, integrated=dict(kernel_us=u)).metrics["runs"][0]
                rows.append(dict(diagnostics(r, 100), failures=r["violations"]))
            self.assertEqual(classify(rows, 0.1), expected)
            self.assertGreater(rows[0]["drain_ms"], 0)
            self.assertEqual(classify(rows[:1], 0.1), "single_window")

    def test_task_and_window_pairing(self):
        x = s.search(
            M,
            2,
            device=B,
            pd=s.PDConfig(prefill_device="h100"),
            prompt=16,
            output=3,
            traffic=dict(traffic, arrivals="regular", duration_ms=2, qps=1000),
            batches=[1],
            certify=dict(
                plans=[{}],
                billing=dict(watts=100, hourly=2),
                blind=dict(seeds=[4, 5], windows_ms=[6], reference="default", draws=10),
            ),
        )[0]
        c = x.metrics["certificate"]["blind"]
        self.assertEqual(c["evaluations"], 4)
        for t, win in zip((2, 6), c["cases"]["base"]["windows"]):
            self.assertEqual(win["duration_ms"], t)
            self.assertEqual(win["delta"]["metrics"]["joules_per_token"]["mean"], 0)
            self.assertEqual(win["trajectories"][0]["samples"], t)

    def test_no_overlap(self):
        for seeds in ([1], [2], [3, 3], [], [True]):
            with self.assertRaises(ValueError):
                play(dict(stress_seeds=[2], blind=dict(seeds=seeds)))
        with self.assertRaises(ValueError):
            play(dict(blind=dict(seeds=[5], windows_ms=[-1])))
