import unittest
from dataclasses import replace
from itertools import product

from ifsim import (
    Model,
    MPCConfig,
    PDConfig,
    Plan,
    RolePool,
    TrafficConfig,
    analyze,
    predict,
    search,
)
from ifsim.mpc import ControlModel, OnlineForecast, State, actions

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
traffic = TrafficConfig(
    qps=1000,
    arrivals="regular",
    duration_ms=20,
    warmup_ms=0,
    gpu_hourly=3,
    scale_interval_ms=2,
    role_pool={"initial": "HH", "mpc": {}},
)
opts = {"pd": PDConfig(prefill_device="h100"), "prompt": 32, "output": 4}
ctrl = ControlModel(
    MPCConfig(mixed_efficiency=0.75), tuple(actions(RolePool(initial="HHH"))), 10, 1, 1, 8, 1, 2, 1, 4, 5, 3
)


class ForecastTests(unittest.TestCase):
    def test_closed_targets_only(self):
        f = OnlineForecast(MPCConfig(season=2, alpha=0.5, prior_qps=1000, risk=2, windows=3), 10)
        self.assertEqual(f.predict()[0]["mean"], 10)
        f.close(4)
        self.assertEqual([x["samples"] for x in f.metrics()], [1, 0, 0])
        self.assertEqual(f.predict()[0]["upper"], 16)
        f.close(12)
        self.assertEqual([x["mean"] for x in f.predict()], [4, 12, 4])
        f.close(8)
        self.assertEqual(f.predict()[1]["mean"], 6)
        self.assertEqual(f.metrics()[2]["bias"], -2)

    def test_boundary_and_causality(self):
        def run(c):
            return predict(model, traffic=c, **opts).metrics["runs"][0]

        s = run(traffic)
        other = run(replace(traffic, qps=5000))
        self.assertEqual(s["mpc_decisions"][0], other["mpc_decisions"][0])
        self.assertEqual(s["mpc_decisions"][1]["forecast"][0]["mean"], 2)
        self.assertEqual([x["samples"] for x in s["forecast_errors"]], [10, 9, 8, 7])
        self.assertAlmostEqual(s["forecast_errors"][0]["mae"], 0.2)
        self.assertEqual(s["card_ms"], 20)
        self.assertEqual(s["mpc_decisions"][0]["net_gain"], 8)

    def test_partial_window(self):
        s = predict(model, traffic=replace(traffic, duration_ms=5), **opts).metrics["runs"][0]
        self.assertEqual(s["forecast_errors"][0]["samples"], 2)
        self.assertEqual(s["mpc_decisions"][-1]["path"][0]["span_ms"], 1)
        # Errors of 2 then 0 give RMSE sqrt(2). Only half a window remains.
        self.assertAlmostEqual(s["mpc_decisions"][-1]["path"][0]["upper_requests"], (2 + 2**0.5) / 2 - 1)

    def test_boundary_work_not_counted_twice(self):
        config = replace(traffic, role_pool={"initial": "HH", "mpc": {"prior_qps": 1000, "risk": 0}})
        s = predict(model, traffic=config, **opts).metrics["runs"][0]
        first = s["mpc_decisions"][0]
        self.assertEqual(first["observed_requests"], 1)
        self.assertGreater(first["p_ms"], 0)
        self.assertEqual([x["upper_requests"] for x in first["path"]], [1, 2, 2, 2])

    def test_validation(self):
        for params in [
            {"windows": 0},
            {"risk": -1},
            {"alpha": 2},
            {"mixed_efficiency": 0},
            {"season": 1.5},
            {"drain_ms": float("nan")},
            {"prior_qps": True},
        ]:
            with self.assertRaises(ValueError):
                MPCConfig(**params)
        for params in [{"mode": "static"}, {"forecast_ms": 10}]:
            with self.assertRaises(ValueError):
                RolePool(mpc={}, **params)


class ControlTests(unittest.TestCase):
    def test_matches_exhaustive_search(self):
        for counts in [(0, 3, 3), (4, 8, 12), (1, 0, 2)]:
            windows = [(10, x) for x in counts]
            initial = State("H", 0, 0)
            result = ctrl.solve(initial, windows)
            scores = []
            for path in product(ctrl.choices, repeat=3):
                state = initial
                violation = cost = changes = 0
                for r, (span, count) in zip(path, windows):
                    if state.lock > 0 and state.roles != r:
                        break
                    state, (v, k, m), _ = ctrl.advance(state, r, span, count)
                    violation += v
                    cost += k
                    changes += m
                else:
                    scores.append((violation, cost + 2 * (state.p + state.d), changes))
            self.assertEqual((result["violation"], result["score"], result["changes"]), min(scores))
            self.assertEqual(result["feasible"], min(scores)[0] == 0)
            self.assertLess(result["evaluated"], len(ctrl.choices) ** 3)

    def test_anticipatory_switch(self):
        initial = State("H", 0, 0)
        windows = [(10, 0), (10, 3), (10, 3)]
        self.assertEqual(ctrl.solve(initial, windows[:1])["path"][0]["roles"], "H")
        plan = ctrl.solve(initial, windows)
        self.assertEqual([x["roles"] for x in plan["path"]], ["PD", "PD", "PDD"])
        self.assertTrue(plan["feasible"])
        self.assertGreater(plan["hold_violation"], 0)
        self.assertEqual(plan["score"], 95)

    def test_switch_cost_and_ramp(self):
        initial = State("PDD", 0, 0)
        slow = replace(ctrl, cfg=replace(ctrl.cfg, switch_weight=100, drain_ms=1))
        self.assertEqual(slow.solve(initial, [(10, 0)])["path"][0]["roles"], "PDD")
        self.assertEqual(ctrl.solve(initial, [(10, 0)])["path"][0]["roles"], "H")
        slow = replace(ctrl, cold=25)
        nxt, _, _ = slow.advance(State("H", 0, 0), "HH", 10, 0)
        self.assertEqual(nxt.ramp, 15)
        path = slow.solve(nxt, [(10, 0)] * 3)["path"]
        self.assertEqual([x["roles"] for x in path], ["HH"] * 3)
        self.assertEqual([x["transition_ms"] for x in path], [10, 5, 0])

    def test_long_blackout(self):
        slow = replace(ctrl, cold=100, ttft=20, tpot=20, choices=("PD",))
        result = slow.solve(State("H", 0, 0), [(10, 1)])
        self.assertFalse(result["feasible"])
        row = result["path"][0]
        self.assertEqual((row["ttft_ms"], row["gap_ms"], row["ramp_left_ms"]), (104, 105, 90))

    def test_retirement_has_own_clock(self):
        for drain in [1, 13]:
            slow = replace(ctrl, warm=28, cfg=replace(ctrl.cfg, drain_ms=drain))
            s = State("HHH", 0, 0)
            rows = []
            for _ in range(3):
                s, _, row = slow.advance(s, "PD", 10, 0)
                rows.append(row)
            self.assertEqual(sum(r["retiring_group_ms"] for r in rows), drain)
            self.assertEqual(sum(r["projected_card_ms"] for r in rows), 60 + drain)
            self.assertEqual(s.retiring, 0)

    def test_infeasibility_and_limits(self):
        for field in ["ttft", "tpot"]:
            result = replace(ctrl, **{field: 0.1}).solve(State("H", 0, 0), [(10, 1)])
            self.assertFalse(result["feasible"])
            self.assertGreater(result["violation"], 0)
        r = predict(model, traffic=traffic, target_ttft_ms=1e-6, **opts)
        self.assertGreater(r.metrics["runs"][0]["mpc_infeasible"], 0)
        self.assertFalse(r.metrics["sustainable"])
        self.assertEqual(len(r.requests), 20)

    def test_search_and_analyze(self):
        policies = [{"initial": "HH", "mpc": {"windows": 3}}, {"initial": "HH", "mode": "static"}]
        rows = search(
            model, 2, batches=[4], traffic=traffic, pool_policies=policies, objective="cost", **opts
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].traffic.role_pool.mpc.windows, 3)
        self.assertLess(rows[0].metrics["cost_per_good_request"], rows[1].metrics["cost_per_good_request"])
        self.assertFalse(
            search(model, 2, batches=[4], traffic=traffic, pool_policies=policies, max_tpot_ms=1e-7, **opts)
        )
        report = analyze(model, Plan(batch=4), traffic=traffic, **opts)["prediction"]
        self.assertIn("forecast_errors", report["metrics"]["runs"][0])
