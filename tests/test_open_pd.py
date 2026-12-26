import json
import unittest
from dataclasses import asdict, replace

from ifsim import (
    AgentConfig,
    Length,
    Model,
    PDConfig,
    PDScaling,
    Plan,
    PrefixCacheConfig,
    Request,
    Step,
    Tenant,
    Tool,
    TrafficConfig,
    analyze,
    predict,
    search,
)

m = Model(128, 2, 8, 2, 16, 256, 512, 4096)
cfg = TrafficConfig(qps=1000, arrivals="regular", duration_ms=20, warmup_ms=0, trace=True, gpu_hourly=3)
pd = PDConfig(prefill_device="h100", route_policy="cache_aware")
cache = PrefixCacheConfig(block_tokens=8, hbm_bytes=16384, shared_tokens=16, topology={})
opts = {"traffic": cfg, "prompt": 32, "output": 4, "pd": pd, "prefix_cache": cache}

trace = [
    Request("p", 16, 2, token_ids=[1] * 16, generated_ids=[2, 2]),
    Request("a", 2, 2, parent_id="p", token_ids=[3] * 2, generated_ids=[4, 5]),
    Request("b", 2, 2, parent_id="p", token_ids=[6, 7], generated_ids=[8, 9]),
    Request("j", 1, 2, parent_ids=("a", "b"), token_ids=[10]),
]
agent = AgentConfig(steps={"a": Step(tools={"x": Tool([[2, 1]], cost=0.01)})})
args = dict(opts, agent=agent, requests=trace, prefix_cache=replace(cache, shared_tokens=0))


class OpenTests(unittest.TestCase):
    def test_baseline(self):
        r = predict(m, **opts)
        self.assertEqual(r.metrics["completed_qps"], 1000)
        self.assertEqual(len(r.requests), 20)
        self.assertEqual(r.metrics["runs"][0]["pd_bytes"], 20 * 32 * 256)
        self.assertEqual(r.metrics["input_tps"], 16800)
        self.assertAlmostEqual(r.metrics["cost"], 40 * 3 / 3600000)

    def test_namespaces(self):
        for group, expected in [(None, 18), ("shared", 19)]:
            t = replace(cfg, tenants=[Tenant("a", prefix_group=group), Tenant("b", prefix_group=group)])
            r = predict(m, **dict(opts, traffic=t))
            self.assertEqual(sum(x["cache_hit_tokens"] for x in r.requests), 16 * expected)
            self.assertEqual(sum(v["arrivals"] for v in r.metrics["tenants"].values()), 20)

    def test_dag_arrivals(self):
        r = predict(m, Plan(batch=4), **args)
        self.assertEqual(len(r.tasks), 20)
        self.assertEqual(len(r.requests), 80)
        self.assertEqual(r.metrics["arrivals"], 20)
        self.assertAlmostEqual(r.metrics["runs"][0]["tool_cost"], 0.2)
        self.assertTrue(all(x["latency_ms"] >= 2 for x in r.tasks))
        self.assertTrue(all(x["join_wait_ms"] > 1 for x in r.requests if x["id"].endswith("/j")))

    def test_dag_loss(self):
        c = replace(cfg, tenants=[Tenant("x", rate_qps=1)])
        r = predict(m, **dict(args, traffic=c))
        self.assertEqual(len(r.requests), 4)
        self.assertEqual(len(r.tasks), 20)
        self.assertEqual(r.metrics["counts"]["limited"], 19)
        self.assertAlmostEqual(r.metrics["runs"][0]["tool_cost"], 0.01)
        self.assertFalse(r.metrics["sustainable"])

    def test_root_timeout(self):
        c = replace(cfg, timeout_ms=0.05, tenants=[Tenant("x", max_active=1)])
        r = predict(m, **dict(args, traffic=c))
        self.assertGreater(r.metrics["counts"]["timeout"], 0)
        self.assertEqual(len(r.requests), 4 * r.metrics["counts"]["completed"])

    def test_empty_seed(self):
        r = predict(m, **dict(opts, traffic=replace(cfg, arrivals="poisson", qps=1e-7)))
        self.assertFalse(r.metrics["sustainable"])
        self.assertIsNone(r.metrics["latency_ms"])

    def test_json(self):
        result = analyze(
            m, traffic=asdict(cfg), pd=asdict(pd), prefix_cache=asdict(cache), prompt=32, output=3
        )
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["prediction"]["tasks"]), 20)

    def test_single_output(self):
        r = predict(m, **dict(opts, output=1))
        self.assertEqual(r.metrics["runs"][0]["pd_bytes"], 0)
        self.assertTrue(all(x["d"] == -1 for x in r.requests))

    def test_restrictions(self):
        with self.assertRaises(ValueError):
            predict(m, **dict(opts, pd=replace(pd, concurrency=2)))
        with self.assertRaises(ValueError):
            predict(m, **dict(opts, traffic=replace(cfg, pd_scaling={"min_p": 2})))
        with self.assertRaises(ValueError):
            predict(m, **dict(args, prefix_cache=cache))
        with self.assertRaises(ValueError):
            predict(m, traffic=replace(cfg, pd_scaling=PDScaling()))
        with self.assertRaises(ValueError):
            PDScaling(min_d=0)

    def test_worker_caps(self):
        c = replace(cfg, pd_scaling={}, min_success=0.1)
        p = replace(pd, prefill_instances=2, decode_instances=3)
        r = predict(m, **dict(opts, traffic=c, pd=p))
        self.assertEqual(r.cards, 5)
        self.assertEqual(r.metrics["runs"][0]["peak_replicas"], 2)

    def test_only_p_grows(self):
        c = replace(cfg, qps=5e6, duration_ms=0.006, pd_scaling={}, scale_interval_ms=0.001, startup_ms=0)
        p = replace(pd, prefill_instances=2, decode_instances=2)
        r = predict(m, **dict(opts, traffic=c, pd=p, output=1))
        self.assertEqual(r.metrics["runs"][0]["P_starts"], 1)
        self.assertEqual(r.metrics["runs"][0]["D_starts"], 0)

    def test_p_handoff(self):
        cfg = replace(
            opts["traffic"],
            qps=6e5,
            duration_ms=0.055,
            tenants=tuple(Tenant(str(i)) for i in range(32)),
            arrivals="burst",
            burst_period_ms=0.06,
            burst_fraction=0.15,
            burst_multiplier=100,
            scale_interval_ms=0.001,
            idle_ms=0.001,
            startup_ms=0,
            storage_gbs=1000,
            host_gbs=1000,
            pd_scaling=PDScaling(target_p=1, target_d=4, warm_blocks=0),
        )
        p = replace(pd, prefill_instances=2, decode_instances=2, prefill_plan=Plan(batch=2))
        r = predict(
            m,
            Plan(batch=4),
            **dict(
                opts,
                prefix_cache=replace(cache, hbm_bytes=2048000),
                pd=replace(p, route_policy="round_robin"),
                traffic=cfg,
                output=32,
            ),
        )
        self.assertGreater(r.metrics["runs"][0]["handoff_bytes"], 0)
        self.assertEqual(len(r.requests), len(r.tasks))

    def test_inventory(self):
        rows = search(m, 3, batches=[1], objective="sustainable_qps", qps_values=[500, 1000], **opts)
        self.assertEqual([r.traffic.qps for r in rows], [1000, 1000, 500, 500])
        self.assertEqual({(r.pd.prefill_instances, r.pd.decode_instances) for r in rows}, {(1, 2), (2, 1)})
        constrained = dict(opts, pd=replace(pd, prefill_device="b200", inventory={"b200": 1, "h100": 2}))
        rows = search(m, 3, batches=[1], objective="sustainable_qps", **constrained)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].pd.prefill_instances, 1)

    def test_tail_and_cost(self):
        for kw in [
            {"max_task_p95_ms": 0.00001},
            {"max_task_p99_ms": 0.00001},
            {"max_cost_per_request": 1e-12},
            {"max_ttft_ms": 0.00001},
            {"min_cache_hit_rate": 0.99},
        ]:
            self.assertEqual(search(m, 2, batches=[1], objective="sustainable_qps", **kw, **opts), [])


class ScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = replace(
            opts["traffic"],
            qps=6e5,
            duration_ms=0.14,
            tenants=(Tenant("a", output=Length(10, 70)), Tenant("b", output=Length(20, 80))),
            arrivals="burst",
            burst_period_ms=0.06,
            burst_fraction=0.15,
            burst_multiplier=100,
            scale_interval_ms=0.001,
            idle_ms=0.001,
            startup_ms=0,
            storage_gbs=1000,
            host_gbs=1000,
            pd_scaling=PDScaling(target_p=1, target_d=4, warm_blocks=2),
        )
        p = replace(pd, prefill_instances=2, decode_instances=2, prefill_plan=Plan(batch=2))
        r = predict(m, Plan(batch=4), **dict(opts, pd=p, traffic=cfg, output=32))
        cls.result = r
        cls.stats = r.metrics["runs"][0]

    def test_load(self):
        self.assertGreater(self.stats["starts"], 0)
        self.assertEqual(self.stats["load_bytes"], 820480 * self.stats["starts"])
        self.assertGreater(self.stats["stops"], 0)
        self.assertEqual(self.stats["peak_replicas"], 4)

    def test_warm(self):
        self.assertGreater(self.stats["warm_bytes"], 0)
        self.assertEqual(
            sum(x["bytes"] for x in self.result.timeline if x["kind"] == "cache_warm"),
            self.stats["warm_bytes"],
        )

    def test_migrate(self):
        r = self.result
        moves = [x for x in r.timeline if x["kind"] == "move_decode"]
        self.assertTrue(moves)
        self.assertEqual(len(moves), self.stats["migration_count"])
        self.assertEqual(self.stats["migrate_bytes"], sum(x["tokens"] * 256 for x in moves))
        self.assertEqual(len(r.requests), len({x["id"] for x in r.requests}))
        for move in moves:
            t = next(
                x["at_ms"]
                for x in r.timeline
                if x["kind"] == "move_complete" and x["id"] == move["id"] and x["at_ms"] >= move["at_ms"]
            )
            self.assertGreater(t, move["at_ms"])
            self.assertFalse(
                any(
                    x["kind"] == "decode" and move["id"] in x["ids"] and move["at_ms"] <= x["start_ms"] < t
                    for x in r.timeline
                )
            )

    def test_card_cost(self):
        s = self.stats
        self.assertAlmostEqual(s["card_ms"], s["P_card_ms"] + s["D_card_ms"])
        self.assertAlmostEqual(s["cost"], s["card_ms"] * 3 / 3600000)
