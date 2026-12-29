"""Cross-path contract tests for the end-to-end Planner."""

import unittest
from dataclasses import replace
from copy import deepcopy

import ifsim as s
from ifsim.validation.contracts import reconstruct
from examples.planner.path_matrix import cases, case, score, run as simulate

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]


def run(m=M, **options):
    return s.predict(
        m, **dict(dict(prompt=16, output=4, device=B, exact_decode=True), **options)
    )


class EndToEndContract(unittest.TestCase):
    def test_eight_paths(self):
        for route in cases:
            with self.subTest(route=route):
                x = simulate(route, "priced")
                a = case(route, "priced", score(x))
                self.assertEqual(a["status"], "checked", a)
                self.assertEqual(a["external"], 0)
                self.assertFalse(a["changed"])
                self.assertGreater(a["tokens"], 0)

    def test_static_clocks(self):
        for flag in (
            "combo",
            "cache_state",
            "host_stream",
            "cuda",
            "speculation",
            "pipeline",
            "sampling",
            "vision",
            "charged_timeline",
            "reserved",
        ):
            x = simulate("static", flag, True)
            g = x.extensions["event_ledger"]
            e = x.extensions["contract"]
            self.assertEqual(e["status"], "checked", (flag, e))
            self.assertFalse(e["external_commits"])
            self.assertAlmostEqual(g["ms"], 8 * 1000 / x.output_tps)
            if flag == "combo":
                self.assertEqual(g["clock_mode"], "exact")
                self.assertEqual(
                    sum(r["kind"] == "cuda_submit" for r in g["events"]), 4
                )
            if flag == "cuda":
                self.assertEqual(g["clock_mode"], "mean")

    def test_strict_versus_diagnostics(self):
        from ifsim.validation.contracts import attach, Contract

        with self.assertRaisesRegex(ValueError, "requires arena"):
            run(integrated=dict(contract=True, arena=False))
        with self.assertRaisesRegex(ValueError, "boolean"):
            run(integrated=dict(contract=dict(strict=1)))
        x = run(integrated=True)
        self.assertFalse(attach(x, {"output": 4}, Contract(False)))
        self.assertEqual(x.extensions["contract"]["status"], "incomplete")
        with self.assertRaisesRegex(ValueError, "unverified contract"):
            attach(x, {"output": 4}, Contract())

    def test_candidate_and_case_controls(self):
        log = []
        selected = s.search(
            M,
            1,
            device=B,
            prompt=16,
            output=4,
            batches=[1],
            certify=dict(
                log=log,
                plans=[{}],
                required=["contract"],
                variants=dict(
                    checked=dict(integrated=dict(contract=True)),
                    other=dict(integrated=True),
                ),
            ),
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].extensions["contract"]["tokens"], 4)
        rejected = next(r for r in log if r["variant"] == "other")
        self.assertEqual(rejected["pricing"]["base"]["missing"], ["contract"])
        from ifsim.planner.certificate import settings
        from ifsim.planner.integration import parse

        for cfg in (
            dict(contract=True),
            dict(arena=dict(mode="reserved")),
            dict(host=dict(max_pending_tokens=1)),
            dict(network=dict(links={"l": 1}, paths=[dict(kind="tp", links=["l"])])),
        ):
            v = dict(integrated=cfg)
            for variant, scenario in ((v, {}), ({}, v)):
                effective = settings(dict(integrated=True), variant, scenario)
                self.assertEqual(parse(effective["integrated"]), parse(cfg))
        inactive = parse(dict(ledger=False))
        with self.assertRaisesRegex(ValueError, "requires arena"):
            parse(
                settings(
                    dict(integrated=inactive), {}, dict(integrated=dict(contract=True))
                )["integrated"]
            )

    def test_corrupt_ledger_components(self):
        x = run(integrated=dict(contract=True))

        def verify(r, key):
            checks = reconstruct(r, {"output": 4})
            self.assertEqual(checks["status"], "failed")
            self.assertIn("contract." + key, checks["failed"])

        y = deepcopy(x)
        y.extensions["event_ledger"]["events"][0]["ms"] += 0.1
        verify(y, "events")
        y = deepcopy(x)
        y.extensions["event_ledger"]["submissions"]["phase/0"]["events"][0]["ms"] += 0.1
        verify(y, "submissions")
        y = deepcopy(x)
        y.execution["integrated_memory"][0]["holes_bytes"] += 1
        verify(y, "peak")
        x = simulate("continuous", "priced", True)
        x.requests[0]["token_ms"][-1] += 1
        verify(x, "requests")

    def test_separate_host_delivery_and_gpu(self):
        for route in (
            "continuous",
            "stream",
            "open",
            "pd",
            "open_pd",
            "prefix",
            "agent",
        ):
            x = simulate(route, "host_stream", True)
            e = x.metrics["contract"]
            self.assertEqual(e["status"], "checked", (route, e))
            self.assertFalse(e["external_commits"])
            self.assertTrue(
                any(
                    r["kind"] == "delivery" for r in x.metrics["event_ledger"]["events"]
                )
            )

    def test_auxiliary_submissions(self):
        cfg = dict(contract=True, ledger=dict(mode="charge", launch_us=0.3))
        x = run(
            requests=[
                dict(
                    id="p",
                    prompt=16,
                    output=4,
                    vision=dict(
                        height=32, width=32, patch=8, merge=2, hidden=32, layers=2
                    ),
                )
            ],
            integrated=cfg,
        )
        self.assertEqual(
            x.metrics["contract"]["checks"]["contract.submissions"], "checked"
        )
        self.assertTrue(
            any(
                e["id"].startswith("late/")
                for e in x.metrics["event_ledger"]["submissions"]["batch/0"]["events"]
            )
        )
        a = simulate("open", "auto_prefix", True)
        self.assertEqual(a.metrics["contract"]["status"], "checked")
        self.assertTrue(
            any(
                r.get("integrated", {}).get("prefix_delta_ms", 0) > 0
                for r in a.timeline
            )
        )

    def test_replicate_denominators(self):
        plan = s.Plan(pp=2, batch=2)
        spec = dict(k=2, acceptance=0.6, seeds=[2, 5, 7])
        agent = cases["agent"]
        for options in (
            dict(
                plan=plan,
                experiment=dict(speculation=spec, pipeline=dict(batches=[1, 1])),
            ),
            dict(
                plan=plan,
                requests=cases["continuous"]["requests"],
                experiment=dict(
                    speculation=spec, pipeline=dict(streaming=True, microbatch_size=1)
                ),
            ),
            dict(agent, agent=replace(agent["agent"], seeds=(2, 5, 7))),
        ):
            x = run(integrated=dict(contract=True), **options)
            data = x.metrics if hasattr(x, "metrics") else x.extensions
            self.assertEqual(data["contract"]["tokens"], 24)
            self.assertEqual(data["contract"]["replicates"], 3)
            rows = data["monte_carlo"]["runs"]
            self.assertEqual([row["contract"]["seed"] for row in rows], [2, 5, 7])
            rows[1]["elapsed_ms"] += 0.5
            self.assertIn("seed/5", reconstruct(x, {"output": 4})["failed"])

    def test_open_trace_retention_is_private(self):
        cfg = dict(cases["open"]["traffic"], trace=False, seeds=[1, 2])
        opts = dict(traffic=cfg)
        plain = run(**opts, integrated=True)
        x = run(**opts, integrated=dict(contract=True))
        self.assertFalse(cfg["trace"])
        self.assertFalse(plain.timeline)
        self.assertTrue(x.timeline)
        self.assertEqual(len(x.requests), 10)
        self.assertEqual(score(x), score(plain))
        self.assertEqual(x.metrics["contract"]["tokens"], 40)

    def test_replay_repeat_and_pp_draft(self):
        for spec in (
            dict(k=2, acceptance=0.5),
            dict(
                k=2, seed=5, request_paths=[dict(acceptance=0.4), dict(acceptance=0.1)]
            ),
        ):
            x = run(
                plan=s.Plan(pp=2, batch=2),
                experiment=dict(speculation=spec, pipeline=dict(batches=[1, 1])),
                integrated=dict(contract=True),
            )
            data = x.extensions
            self.assertEqual(data["contract"]["external_commits"], 0)
            self.assertAlmostEqual(data["event_ledger"]["ms"], data["pipeline"]["ms"])

    def test_distinguish_history_from_cancelled_tail(self):
        from ifsim.validation.workload import truncated_tokens

        tail = dict(output=8, token_ms=[1, 2, 3], truncated_tokens=5)
        self.assertEqual(truncated_tokens(tail), 5)
        dialog = dict(
            tail, raw_prompt_tokens=16, truncated_tokens=2, output_truncated_tokens=5
        )
        self.assertEqual(truncated_tokens(dialog), 7)
        self.assertEqual(truncated_tokens(dict(dialog, output=3)), 7)

    def test_require_named_checks_on_search(self):
        log = []
        rows = s.search(
            M,
            1,
            batches=[1],
            prompt=16,
            output=4,
            device=B,
            certify=dict(
                log=log,
                plans=[{}],
                workload=dict(
                    required_checks=["contract.submissions", "contract.peak"]
                ),
                variants=dict(
                    verified=dict(integrated=dict(contract=True)), default={}
                ),
            ),
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            [r["variant"] for r in log if r["status"] == "accepted"], ["verified"]
        )

    def test_draining_different_releases(self):
        x = run(
            requests=[s.Request("a", 16, 5), s.Request("b", 8, 4)],
            prefill_chunk_size=8,
            plan=s.Plan(batch=2, pp=2),
            integrated=dict(contract=True),
            experiment=dict(pipeline=dict(microbatch_size=1)),
            cuda=dict(cuda_graph=True, capture_us=10),
        )
        row = x.timeline[1]
        events = x.metrics["event_ledger"]
        stamp = x.requests[0]["token_ms"][0]
        self.assertLess(stamp, row["end_ms"])
        self.assertAlmostEqual(
            stamp,
            row["end_ms"] - row["pipeline"]["ms"] + row["pipeline"]["release_ms"]["a"],
        )
        self.assertIn("batch/1/micro/0", events["submissions"])
        self.assertIn("batch/1/micro/1", events["submissions"])
        self.assertEqual(x.metrics["contract"]["external_commits"], 0)

    def test_peak_rank_and_longest_rank(self):
        x = run(
            replace(M, experts=8, top=2, expert_dim=256),
            plan=s.Plan(batch=3, pp=2, ep=2),
            moe=dict(chunks=2),
            prefill_chunk_size=8,
            requests=[
                s.Request("a", 16, 5),
                s.Request("b", 8, 4),
                s.Request("c", 48, 2, 0.005),
            ],
            integrated=dict(contract=True),
            experiment=dict(pipeline=dict(microbatch_size=1, streaming=True)),
        )
        row = x.timeline[0]
        self.assertNotEqual(row["ep"]["peak_rank"], row["ep"]["critical_source"])
        self.assertEqual({r["rank"] for r in row["integrated_memory"]}, {0, 1})
        self.assertEqual(
            x.peak_bytes, max(r["peak_bytes"] for r in row["integrated_memory"])
        )

    def test_interval_not_just_peak(self):
        x = run(
            requests=[s.Request("p", 16, 4)],
            integrated=dict(timeline=True, contract=True),
        )
        first = x.timeline[0]["pipeline"]["events"][0]["segments"][0]
        first["speed"] = 0.0
        self.assertIn("contract.resources", reconstruct(x, {"output": 4})["failed"])

    def test_round_clock_independent_of_kernel_order(self):
        from math import fsum

        model = s.Model(256, 4, 4, 2, 64, 512, 1024, 8192)
        opts = dict(
            requests=[s.Request(str(i), 5, n) for i, n in enumerate((8, 1, 16, 1))]
        )
        runs = [
            s.predict(model, s.Plan(batch=4), cuda=mode, **opts)
            for mode in (None, s.CudaConfig(arbitration="round"))
        ]
        self.assertEqual(runs[0].requests, runs[1].requests)
        for a, b in zip(runs[0].timeline, runs[1].timeline, strict=True):
            self.assertEqual(a["ms"], fsum(a["ops_ms"].values()))
            self.assertEqual(a["ms"], b["ms"])
            self.assertEqual(a["end_ms"], b["end_ms"])


class PublishedCases(unittest.TestCase):
    def test_controls(self):
        import csv
        from examples.planner.price_controls import verify
        from pathlib import Path

        table = Path(__file__).parents[1] / "docs/data/controls-v215.csv"
        with table.open(encoding="utf8", newline="") as f:
            baseline = list(csv.DictReader(f))
        self.assertEqual(len(baseline), 31)
        for row, actual in zip(baseline, verify(), strict=True):
            for k, v in actual.items():
                if isinstance(v, str):
                    self.assertEqual(row[k], v)
                else:
                    self.assertAlmostEqual(
                        float(row[k]), v, delta=max(1e-13, abs(v) * 1e-9)
                    )

    def test_matrix_coverage(self):
        import csv
        import json
        from examples.planner.path_matrix import baseline, compare, overrides, setups
        from pathlib import Path

        root = Path(__file__).parents[1] / "docs/data"
        prior = baseline(root / "paths-v2828.csv")
        settings = json.loads((root / "paths-v215-settings.json").read_text("utf8"))
        self.assertEqual(settings, {k: overrides(k) for k in setups})
        with (root / "paths-v215.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 384)
        self.assertEqual(
            {(r["route"], r["setting"]) for r in rows},
            {(p, v) for p in cases for v in setups},
        )
        for row in rows:
            from examples.planner.path_matrix import FIELDS

            for field in FIELDS:
                row[field] = float(row[field]) if row[field] else None
            self.assertEqual(compare(row, prior), row["vs_v2828"])
            if row["status"] == "checked":
                self.assertEqual(row["external"], "0")
                self.assertGreater(int(row["tokens"]), 0)
                self.assertGreater(int(row["memory_entries"]), 0)
        self.assertEqual(sum(row["vs_v2828"] == "newly_supported" for row in rows), 12)

    def test_128_points_and_gap(self):
        from pathlib import Path
        import json
        from examples.planner.acceptance_grid import read, compare

        folder = Path(__file__).parents[1] / "docs/data"
        baseline = read(folder / "b200-v2828.csv")
        now = read(folder / "b200-v215.csv")
        diff = compare(baseline, now)
        self.assertEqual(sum(int(r["requests"]) for r in now.values()), 21120)
        self.assertEqual(sum(int(r["intervals"]) for r in now.values()), 21605760)
        for name, c in [
            ("bf16/ideal", 9),
            ("bf16/hardware_aware", 7),
            ("nvfp4/ideal", 28),
            ("nvfp4/hardware_aware", 15),
        ]:
            q, m = name.split("/")
            block = diff[name]
            self.assertEqual(block["changes"], 0)
            self.assertEqual(block["current"]["max_c"], c)
            self.assertEqual(max(block["max_delta"].values()), 0)
            strict = [
                i
                for (k, i, s), r in now.items()
                if k == q
                and s == m
                and float(r["ttft_ms"]) <= 2000
                and float(r["max_itl_ms"]) <= 30
            ]
            self.assertEqual(strict, [1, 2])
        r = json.loads((folder / "gap-v215.json").read_text(encoding="utf8"))
        (e,) = r["events"]
        self.assertEqual(
            (e["round"], e["decode_rows"], e["prefill_rows"]), (1026, 5, 16379)
        )
        self.assertAlmostEqual(sum(e["ops_ms"].values()), r["to_ms"] - r["from_ms"])
        self.assertAlmostEqual(
            float(now["bf16", 7, "hardware_aware"]["max_itl_ms"]), r["duration_ms"]
        )

    def test_refined_admission(self):
        from pathlib import Path
        import csv
        from examples.planner.acceptance_grid import read
        from examples.planner.acceptance_focus import BOUNDARIES

        folder = Path(__file__).parents[1] / "docs/data"
        base = read(folder / "b200-v215.csv")
        with (folder / "boundary-v215.csv").open(encoding="utf8", newline="") as f:
            for current, key in zip(csv.DictReader(f), BOUNDARIES, strict=True):
                q, n, model = key
                self.assertEqual(
                    (
                        current["quant"],
                        int(current["concurrency"]),
                        current["performance_model"],
                    ),
                    key,
                )
                self.assertTrue(
                    {"operators", "staged"} <= set(current["applied"].split("|"))
                )
                self.assertEqual(int(current["requests"]), n * 10)
                self.assertEqual(int(current["intervals"]), n * 10 * 1023)
                self.assertEqual(base[key]["status"], "accepted")
                self.assertGreater(
                    float(current["ttft_ms"]), float(base[key]["ttft_ms"])
                )
                passes = (
                    float(current["ttft_ms"]) <= 2000
                    and float(current["tpot_ms"]) <= 30
                )
                self.assertEqual(passes, current["status"] == "accepted")
                self.assertEqual(passes, n <= (5 if q == "bf16" else 14))
        with (folder / "single-v215.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertAlmostEqual(
                float(r["output_tps"]),
                1024000 / (float(r["ttft_ms"]) + 1023 * float(r["tpot_ms"])),
            )
            self.assertIn("contract", r["applied"].split("|"))

    def test_cli_policy_files(self):
        import json
        from pathlib import Path

        root = Path(__file__).parents[1] / "examples" / "planner"
        model_root = Path(__file__).parents[1] / "examples" / "models"
        policy = json.loads((root / "acceptance-policy.json").read_text("utf8"))
        opts = json.loads((root / "acceptance-certify.json").read_text("utf8"))
        log = []
        rows = s.search(
            s.Model.from_hf(model_root / "qwen3.8-27b"),
            1,
            batches=[1],
            prompt=16,
            output=2,
            device=B,
            performance_model="hardware_aware",
            integrated=policy,
            certify=dict(opts, log=log),
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].extensions["contract"]["status"], "checked")
        self.assertEqual({r["variant"] for r in log}, {"bf16", "nvfp4"})
        for candidate in log:
            self.assertEqual(candidate["status"], "accepted")
            used = set(candidate["pricing"]["base"]["applied"])
            self.assertTrue({"contract", "operators", "staged"} <= used)
            expected = {"bf16": 6.886, "nvfp4": 2.006}[candidate["variant"]]
            self.assertAlmostEqual(
                candidate["cases"]["base"][0]["ttft_ms"], expected, places=3
            )

    def test_refined_capacity_grid(self):
        import csv
        from pathlib import Path
        from examples.planner.acceptance_grid import compare, read
        from examples.planner.acceptance_focus import BOUNDARIES

        folder = Path(__file__).parents[1] / "docs/data"
        base = read(folder / "b200-v215.csv")
        grid = read(folder / "b200-refined-v215.csv")
        self.assertEqual(sum(int(r["requests"]) for r in grid.values()), 21120)
        self.assertEqual(sum(int(r["intervals"]) for r in grid.values()), 21605760)
        with (folder / "boundary-v215.csv").open(encoding="utf8", newline="") as f:
            for row, key in zip(csv.DictReader(f), BOUNDARIES, strict=True):
                self.assertEqual(row, grid[key])
        for (q, n, mode), r in grid.items():
            with self.subTest(quant=q, c=n, mode=mode):
                self.assertEqual(10 * n, int(r["requests"]))
                self.assertEqual(10230 * n, int(r["intervals"]))
                self.assertTrue({"operators", "staged"} <= set(r["applied"].split("|")))
                self.assertEqual(
                    mode == "hardware_aware",
                    "hardware_aware" in r["applied"].split("|"),
                )
                self.assertAlmostEqual(
                    float(r["input_tps"]), 8 * float(r["output_tps"]), delta=1e-6
                )
                self.assertGreaterEqual(float(r["max_itl_ms"]), float(r["tpot_ms"]))
                self.assertGreater(
                    float(r["ttft_ms"]), float(base[q, n, mode]["ttft_ms"])
                )
                self.assertLess(
                    float(r["output_tps"]), float(base[q, n, mode]["output_tps"])
                )
                self.assertEqual(
                    r["status"] == "accepted",
                    float(r["ttft_ms"]) <= 2000 and float(r["tpot_ms"]) <= 30,
                )
                self.assertEqual(r["peak_gib"], base[q, n, mode]["peak_gib"])
        comparison = compare(base, grid)
        for q, mode, max_c, flips in [
            ["bf16", "ideal", 9, 0],
            ["bf16", "hardware_aware", 5, 2],
            ["nvfp4", "ideal", 27, 1],
            ["nvfp4", "hardware_aware", 14, 1],
        ]:
            report = comparison[q + "/" + mode]
            self.assertEqual(report["changes"], flips)
            self.assertEqual(report["current"]["max_c"], max_c)
            self.assertEqual(report["current"]["best_c"], max_c)
            ok = [
                i
                for (kind, i, m), r in grid.items()
                if m == mode and q == kind and r["status"] == "accepted"
            ]
            self.assertEqual(ok, list(range(1, max_c + 1)))
            strict = [i for i in ok if float(grid[q, i, mode]["max_itl_ms"]) <= 30]
            self.assertEqual(strict, [1, 2])
