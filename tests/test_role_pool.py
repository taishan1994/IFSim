import unittest
from dataclasses import replace

from ifsim import (
    AgentConfig,
    Model,
    PDConfig,
    Plan,
    PrefixCacheConfig,
    Request,
    RolePool,
    Step,
    Tool,
    TrafficConfig,
    predict,
    search,
)
from ifsim.role_pool import expected

m = Model(128, 2, 8, 2, 16, 256, 512, 4096)
cfg = TrafficConfig(qps=1000, arrivals="regular", duration_ms=20, warmup_ms=0, trace=True, gpu_hourly=3)
pd = PDConfig(prefill_device="h100", route_policy="cache_aware")
cache = PrefixCacheConfig(block_tokens=8, hbm_bytes=16384, shared_tokens=16, topology={})
opts = {"traffic": cfg, "prompt": 32, "output": 4, "pd": pd, "prefix_cache": cache}

moe = Model(256, 2, 4, 2, 64, 512, 1024, 8192, experts=8, top=2, expert_dim=128, shared_dim=128)


def run_pool(initial, *, model=m, plan=None, traffic=cfg, output=4, policy="cache_aware", **params):
    c = replace(traffic, role_pool=RolePool(initial=initial, **params))
    return predict(
        model,
        plan or Plan(batch=4),
        **dict(opts, traffic=c, pd=replace(pd, route_policy=policy), output=output),
    )


class RoleTests(unittest.TestCase):
    def test_one_physical_bill(self):
        r = run_pool("H-", mode="static")
        s = r.metrics["runs"][0]
        self.assertEqual((r.cards, s["peak_cards"], s["pd_bytes"]), (2, 1, 0))
        self.assertAlmostEqual(s["card_ms"], s["end_ms"])
        self.assertAlmostEqual(s["cost"], s["card_ms"] * 3 / 3600000)
        self.assertGreater(s["cache_tokens"]["hbm"], 0)

    def test_switch(self):
        c = replace(cfg, scale_interval_ms=0.1, idle_ms=1)

        def simulate(reuse):
            r = run_pool("HH", traffic=c, switch_ms=0.01, reuse_fraction=reuse)
            self.assertEqual(len(r.requests), 20)
            s = r.metrics["runs"][0]
            self.assertAlmostEqual(
                s["card_ms"], sum(s[k + "_card_ms"] for k in ["P", "D", "H", "transition"])
            )
            self.assertLessEqual(s["card_ms"], 2 * s["end_ms"] + 1e-6)
            self.assertEqual(s["switches"], 3)
            self.assertGreaterEqual(s["switch_group_ms"], 0.029999)
            self.assertGreater(s["pd_bytes"], 0)
            return s

        warm = simulate(1)
        partial = simulate(0.5)
        cold = simulate(0)
        self.assertEqual(warm["load_bytes"], 0)
        self.assertEqual(warm["reused_bytes"], cold["load_bytes"])
        self.assertEqual(partial["load_bytes"] * 2, cold["load_bytes"])
        self.assertGreater(cold["switch_group_ms"], warm["switch_group_ms"])

    def test_migrate(self):
        c = replace(cfg, qps=1e6, duration_ms=0.06, scale_interval_ms=0.04, idle_ms=0.04)
        for migrate in [True, False]:
            r = run_pool(
                "PDD", plan=Plan(batch=32), traffic=c, output=40, mode="split", min_active=2, migrate=migrate
            )
            s = r.metrics["runs"][0]
            self.assertEqual(len({x["id"] for x in r.requests}), 60)
            self.assertEqual(s["migration_count"] > 0, migrate)
            self.assertEqual(s["migrate_bytes"] > 0, migrate)
            self.assertEqual(s["final_roles"].count("-"), 1)

    def test_dp_ep(self):
        c = replace(cfg, qps=1e6, duration_ms=0.06, scale_interval_ms=0.01)
        for initial, mode in [("HH", "static"), ("HH", "auto")]:
            r = run_pool(
                initial,
                model=moe,
                plan=Plan(dp=2, ep=2, batch=4),
                traffic=c,
                policy="round_robin",
                mode=mode,
                switch_ms=0.001,
            )
            s = r.metrics["runs"][0]
            self.assertEqual((len(r.requests), r.cards, s["peak_cards"]), (60, 8, 8))
            self.assertEqual({x["dr"] for x in r.requests}, {0, 1})
            self.assertEqual({x["pr"] for x in r.requests}, {0, 1})
            if mode == "static":
                self.assertGreater(s["mixed_rounds"], 0)
                self.assertEqual(s["pd_bytes"], 0)
                self.assertEqual(len({(x["p"], x["pr"]) for x in r.requests}), 8)
                self.assertTrue(all(x["p"] == x["d"] and x["pr"] == x["dr"] for x in r.requests))
            else:
                self.assertGreater(s["pd_bytes"], 0)
                self.assertEqual(s["final_roles"], "PD")

    def test_forecast(self):
        c = replace(cfg, arrivals="burst", burst_period_ms=10, burst_fraction=0.2, burst_multiplier=6)
        self.assertAlmostEqual(expected(c, 1, 11), 10)
        self.assertAlmostEqual(expected(c, 9, 11), 3.5)
        c = replace(
            cfg, qps=5e5, duration_ms=0.05, scale_interval_ms=0.01, startup_ms=0.001, arrivals="poisson"
        )
        r = run_pool("H-", traffic=c, utilization=0.2, forecast_ms=0.01, switch_ms=0.001)
        s = r.metrics["runs"][0]
        self.assertEqual(s["forecast_starts"], 1)
        self.assertGreater(s["load_bytes"], 0)
        self.assertEqual(next(x for x in r.timeline if x["kind"] == "role_change")["at_ms"], 0)

    def test_search(self):
        policies = [{"initial": "HH", "mode": "static"}, {"initial": "H-", "mode": "static"}]
        rows = search(m, 2, batches=[4], objective="cost", pool_policies=policies, **opts)
        self.assertEqual([x.traffic.role_pool.initial for x in rows], ["H-", "HH"])
        self.assertEqual(search(m, 1, batches=[4], objective="cost", pool_policies=policies, **opts), [])
        self.assertFalse(search(m, 2, batches=[4], pool_policies=policies, max_task_p99_ms=1e-7, **opts))
        rows = search(
            moe, 4, batches=[4], dp_sizes=[2], ep_sizes=[2], pool_policies=[{"initial": "H"}], **opts
        )
        self.assertEqual(rows[0].cards, 4)

    def test_dag(self):
        traffic = replace(
            cfg, role_pool={"initial": "HH", "switch_ms": 0.001}, scale_interval_ms=0.1, idle_ms=1
        )
        trace = [
            Request("p", 16, 2, token_ids=[1] * 16, generated_ids=[2, 2]),
            Request("a", 2, 2, parent_id="p", token_ids=[3] * 2, generated_ids=[4, 5]),
            Request("b", 2, 2, parent_id="p", token_ids=[6, 7], generated_ids=[8, 9]),
            Request("j", 1, 2, parent_ids=("a", "b"), token_ids=[10]),
        ]
        agent = AgentConfig(steps={"a": Step(tools={"x": Tool([[2, 1]], cost=0.01)})})
        args = dict(
            opts, traffic=traffic, agent=agent, requests=trace, prefix_cache=replace(cache, shared_tokens=0)
        )
        r = predict(m, Plan(batch=4), **args)

        self.assertEqual((len(r.tasks), len(r.requests)), (20, 80))
        self.assertAlmostEqual(r.metrics["runs"][0]["tool_cost"], 0.2)

    def test_validation(self):
        for kw in [
            {"initial": "PP"},
            {"initial": "H", "mode": "split"},
            {"reuse_fraction": 2},
            {"forecast_ms": -1},
        ]:
            with self.assertRaises(ValueError):
                RolePool(**kw)
        with self.assertRaises(ValueError):
            replace(cfg, role_pool={}, pd_scaling={})
        c = replace(cfg, role_pool={})
        for bad in [{"prefill_device": "b200"}, {"inventory": {"h100": 1}}, {"budget_per_hour": 5}]:
            with self.assertRaises(ValueError):
                predict(m, **dict(opts, traffic=c, pd=replace(pd, **bad)))
        with self.assertRaises(ValueError):
            predict(m, traffic=c)
