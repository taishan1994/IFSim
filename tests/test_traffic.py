import json
import unittest
from dataclasses import replace
from random import Random

from ifsim import Length, Model, Plan, Tenant, TrafficConfig, analyze, predict, search

M = Model(128, 2, 8, 2, 16, 256, 512, 4096)
BASE = TrafficConfig(qps=1000, arrivals="regular", duration_ms=20, warmup_ms=0, trace=True)


def replay(batch=1, **updates):
    return predict(M, Plan(batch=batch), prompt=32, output=4, traffic=replace(BASE, **updates))


class TrafficTests(unittest.TestCase):
    def test_pareto(self):
        d = Length(2, 20, 1.25)
        rng = Random(11)
        x = [d.sample(rng) for _ in range(10000)]
        self.assertEqual((min(x), max(x)), (2, 20))
        self.assertGreater(x.count(2), x.count(10))
        self.assertEqual(Length(7, 7).sample(rng), 7)

    def test_paired_bursts(self):
        c = replace(
            BASE,
            arrivals="poisson",
            duration_ms=1000,
            tenants=[Tenant("a", prompt=Length(1, 32)), Tenant("b")],
        )
        plain = list(c.generate(42, 1, 2))
        burst = list(replace(c, arrivals="burst").generate(42, 1, 2))
        self.assertEqual([(t.name, r.prompt) for t, r in plain], [(t.name, r.prompt) for t, r in burst])
        self.assertGreater(sum(r.arrival_ms < 200 for t, r in burst), 450)
        self.assertTrue(880 < len(plain) < 1120)
        self.assertEqual(list(c.generate(42, 1, 2)), plain)

    def test_bad_configuration(self):
        for opts in [
            {"qps": 0},
            {"tenants": []},
            {"seeds": [1, 1]},
            {"burst_fraction": 1},
            {"shed_at": 200},
            {"max_loss": 1.1},
            {"min_replicas": 2},
            {"policy": "random"},
        ]:
            with self.assertRaises(ValueError):
                replace(BASE, **opts)
        with self.assertRaises(ValueError):
            replay(tenants=[Tenant("a", reserved=1), Tenant("b")])
        with self.assertRaises(ValueError):
            replay(tenants=[Tenant("a", prompt=4096)])

    def test_window(self):
        r = replay(warmup_ms=10)
        self.assertEqual(r.metrics["arrivals"], 20)
        self.assertEqual(r.metrics["total_requests"], 30)
        self.assertEqual(r.metrics["completed_qps"], 1000)
        self.assertEqual(r.metrics["input_tps"], 32000)
        self.assertEqual(r.metrics["output_tps"], 4000)
        self.assertTrue(r.metrics["sustainable"])
        self.assertEqual(r.metrics["runs"][0]["backlog"], [0, 0])

    def test_mixed_round(self):
        r = replay(batch=4, qps=1e7, duration_ms=0.003)
        rounds = [x for x in r.timeline if x["kind"] == "round"]
        self.assertTrue(any(any(x["decode"]) and not all(x["decode"]) for x in rounds))
        self.assertEqual(r.metrics["counts"]["completed"], len(r.requests))
        self.assertGreater(r.metrics["runs"][0]["drain_ms"], 0)

    def test_isolated_cost(self):
        r = replay()
        ref = predict(M, prompt=32, output=4, exact_decode=True)
        self.assertAlmostEqual(r.requests[0]["ttft_ms"], ref.ttft_ms)
        self.assertAlmostEqual(r.requests[0]["latency_ms"], ref.ttft_ms + 3 * ref.tpot_ms)
        self.assertEqual(r.metrics["weights_bytes"], ref.peak.weights)

    def test_fine_event_replay_requeues(self):
        cfg = dict(
            fusion=dict(replay_top=1),
            sensitivity=dict(
                fine_charge=dict(
                    apply=True,
                    event_replay=True,
                    models=["fusion_global"],
                    phase="split",
                )
            ),
        )
        baseline = replay(qps=1000, duration_ms=20)
        fine = predict(
            M,
            Plan(batch=1),
            prompt=32,
            output=4,
            traffic=replace(BASE, qps=1000, duration_ms=20),
            integrated=cfg,
        )
        report = fine.pricing["fine_event_replay"]
        self.assertTrue(report["enabled"])
        self.assertGreaterEqual(report["replayed_elapsed_ms"], report["baseline_elapsed_ms"])
        self.assertGreater(
            sum(x.get("fine_overhead_ms", 0) for x in fine.timeline), 0
        )
        self.assertEqual(fine.pricing["fine_projection"]["delta"]["ttft_ms"], 0.0)
        self.assertTrue(
            all(row["total_charge_ms"] == 0.0 for row in fine.pricing["fine_sensitivity"]["rows"])
        )
        self.assertNotIn("fine_event_replay", baseline.pricing)

    def test_fine_event_replay_cost_search(self):
        cfg = dict(
            fusion=dict(replay_top=1),
            sensitivity=dict(
                fine_charge=dict(
                    apply=True,
                    event_replay=True,
                    models=["fusion_global"],
                    phase="split",
                )
            ),
        )
        rows = search(
            M,
            1,
            traffic=replace(BASE, qps=10, duration_ms=1000, min_samples=1, gpu_hourly=1),
            integrated=cfg,
            objective="cost",
            qps_values=[10],
            batches=[1],
            prompt=32,
            output=4,
        )
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0].metrics["search_metrics"]["cost_per_good_request"], 0)
        self.assertTrue(rows[0].pricing["fine_event_replay"]["enabled"])

    def test_fine_event_replay_multi_candidate_pareto(self):
        cfg = dict(
            fusion=dict(replay_top=1),
            sensitivity=dict(
                fine_charge=dict(
                    apply=True,
                    event_replay=True,
                    models=["fusion_global"],
                    phase="split",
                )
            ),
        )
        rows = search(
            M,
            1,
            traffic=replace(BASE, qps=10, duration_ms=1000, min_samples=1, gpu_hourly=1),
            integrated=cfg,
            objective="cost",
            pareto=True,
            qps_values=[10, 20],
            batches=[1, 2],
            prompt=32,
            output=4,
        )
        self.assertEqual(len(rows), 2)
        for row in rows:
            search_metrics = row.metrics["search_metrics"]
            self.assertTrue(search_metrics["pareto"])
            self.assertEqual(search_metrics["pareto_metrics"], ("good_qps", "latency_p99_ms", "cost_per_good_request"))
            self.assertEqual(row.pricing["fine_multi_search"]["candidate_count"], 4)
            self.assertTrue(row.pricing["fine_multi_search"]["event_replay"])
            self.assertEqual(row.pricing["fine_multi_search"]["pareto_count"], 2)
            self.assertEqual(row.pricing["fine_search"]["cost"], search_metrics["cost_per_good_request"])
            self.assertEqual(row.pricing["fine_search"]["dynamic_cost"]["candidate_count"], 4)

    def test_fine_theory_calibration_scales_event_charge(self):
        cfg = dict(
            fusion=dict(replay_top=1),
            sensitivity=dict(
                fine_charge=dict(
                    apply=True,
                    event_replay=True,
                    models=["fusion_global"],
                    calibration={"runtime_factor": 2.0, "source": "test_fit"},
                )
            ),
        )
        row = predict(
            M,
            Plan(batch=1),
            prompt=32,
            output=4,
            traffic=replace(BASE, qps=1000, duration_ms=20),
            integrated=cfg,
        )
        self.assertEqual(row.pricing["calibration"]["runtime_factor"], 2.0)
        self.assertEqual(row.pricing["calibration"]["source"], "test_fit")
        self.assertAlmostEqual(row.pricing["fine_event_replay"]["overhead"]["prefill_ms"], 1.26)

    def test_rate(self):
        r = replay(tenants=[Tenant("x", rate_qps=100, burst=2)])
        self.assertEqual(r.metrics["counts"], {"limited": 17, "completed": 3})
        self.assertFalse(r.metrics["sustainable"])

    def test_shed_and_reject(self):
        for priority, status in [(0, "shed"), (1, "rejected")]:
            r = replay(
                tenants=[Tenant("x", priority=priority)],
                max_queue=3,
                shed_at=2,
                min_replicas=0,
                startup_ms=25,
            )
            self.assertEqual(r.metrics["counts"][status], 18 - priority)
            self.assertEqual(r.metrics["completed_qps"], 0)
            self.assertFalse(r.metrics["sustainable"])

    def test_expire(self):
        r = replay(min_replicas=0, startup_ms=30, timeout_ms=2)
        self.assertEqual(r.metrics["counts"], {"timeout": 20})
        self.assertTrue(all(x["end_ms"] == x["arrival_ms"] + 2 for x in r.requests))
        self.assertFalse(r.metrics["sustainable"])

    def test_admission(self):
        for policy, order in [("priority", "aaaabb"), ("fair", "aabaab"), ("fcfs", "babaaa")]:
            r = replay(
                tenants=(Tenant("a", priority=1, weight=3), Tenant("b")),
                min_replicas=0,
                startup_ms=5,
                policy=policy,
            )
            self.assertEqual("".join(x["tenant"] for x in r.requests[:6]), order)

    def test_reserved_and_max_active(self):
        r = replay(
            batch=4,
            tenants=[Tenant("a", reserved=2), Tenant("b", reserved=1, max_active=1)],
            min_replicas=0,
            startup_ms=15,
        )
        owner = {x["id"]: x["tenant"] for x in r.requests}
        for x in r.timeline:
            if x["kind"] == "round":
                users = [owner[i] for i in x["ids"]]
                self.assertLessEqual(users.count("a"), 3)
                self.assertLessEqual(users.count("b"), 1)

    def test_cold_shared_storage(self):
        r = replay(min_replicas=0, max_replicas=2, storage_gbs=0.1, startup_ms=1, scale_interval_ms=1)
        w = r.metrics["weights_bytes"]
        ready = [x["at_ms"] for x in r.timeline if x["kind"] == "ready"]
        self.assertAlmostEqual(ready[0], 2 * w / 100000)
        self.assertAlmostEqual(ready[1], 1 + 2 * w / 100000)
        self.assertAlmostEqual(r.metrics["runs"][0]["loaded_bytes"], 2 * w)
        self.assertGreaterEqual(min(x["end_ms"] for x in r.requests), ready[0])

    def test_downscale(self):
        r = replay(
            min_replicas=0,
            startup_ms=1,
            idle_ms=0.5,
            scale_interval_ms=0.5,
            qps=100,
            duration_ms=80,
            gpu_hourly=3,
        )
        s = r.metrics["runs"][0]
        self.assertEqual(s["starts"], 8)
        self.assertEqual(s["stops"], 8)
        self.assertLess(s["card_ms"], 80)
        self.assertAlmostEqual(s["cost"], 3 * s["card_ms"] / 3600000)

    def test_growth(self):
        r = replay(qps=1e7, duration_ms=0.004, max_queue=100)
        self.assertIn("backlog_growth", r.metrics["runs"][0]["violations"])
        self.assertEqual(r.metrics["counts"]["completed"], 40)
        self.assertFalse(r.metrics["sustainable"])

    def test_tenant_slo(self):
        r = replay(min_success=0.01, max_loss=1, tenants=[Tenant("a", min_success=1, rate_qps=100)])
        self.assertEqual(r.metrics["runs"][0]["violations"], ["tenant:a"])

    def test_sweep(self):
        opts = {
            "traffic": BASE,
            "prompt": 32,
            "output": 4,
            "batches": [1],
            "objective": "sustainable_qps",
            "qps_values": [1000, 2000],
            "replica_limits": [1, 2],
        }
        rows = search(M, 1, **opts)
        self.assertEqual([r.traffic.qps for r in rows], [2000, 1000])
        self.assertEqual(search(M, 1, max_ttft_ms=0.000001, **opts), [])
        self.assertEqual(search(M, 1, max_tpot_ms=0.000001, **opts), [])
        self.assertEqual(
            search(M, 1, **dict(opts, traffic=replace(BASE, gpu_hourly=3)), max_cost_per_request=1e-12), []
        )
        self.assertEqual(
            search(M, 1, **dict(opts, traffic=replace(BASE, tenants=[Tenant("x", rate_qps=1000)])))[
                0
            ].traffic.qps,
            1000,
        )

    def test_busy_conservation(self):
        r = replay(
            batch=3,
            tenants=(Tenant("a"), Tenant("b")),
            seeds=[2, 5],
            arrivals="burst",
            burst_period_ms=4,
            qps=10000,
        )
        self.assertAlmostEqual(
            sum(x["good_qps"] for x in r.metrics["tenants"].values()), r.metrics["good_qps"]
        )
        for run in r.metrics["runs"]:
            self.assertEqual(run["arrivals"], sum(run["counts"].values()))
            self.assertLessEqual(run["busy_instances"], 1)
            self.assertEqual(
                run["backlog"][1] - run["backlog"][0],
                run["arrivals"] - run["completed_in_window"] - run["losses"],
            )

    def test_chunk_budget(self):
        r = predict(
            M,
            Plan(batch=3),
            traffic=replace(BASE, qps=1e7, duration_ms=0.002),
            prompt=11,
            output=3,
            prefill_chunk_size=5,
            max_num_batched_tokens=6,
        )
        self.assertTrue(
            all(sum(x["queries"]) <= 6 and max(x["queries"]) <= 5 for x in r.timeline if x["kind"] == "round")
        )
        self.assertTrue(all(x["status"] == "completed" for x in r.requests))

    def test_tenant_queue_limit(self):
        r = replay(min_replicas=0, startup_ms=30, tenants=(Tenant("a", max_queue=2), Tenant("b")))
        self.assertEqual(r.metrics["tenants"]["a"]["counts"]["completed"], 2)
        self.assertGreater(r.metrics["tenants"]["a"]["counts"]["rejected"], 0)
        self.assertNotIn("rejected", r.metrics["tenants"]["b"]["counts"])

    def test_json_analysis(self):
        import dataclasses

        cfg = replace(BASE, seeds=(1, 2), tenants=[Tenant("a", prompt=Length(1, 32))])
        report = analyze(M, traffic=dataclasses.asdict(cfg), output=2)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["prediction"]["metrics"]["arrivals"], 40)
