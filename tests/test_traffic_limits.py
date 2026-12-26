"""Search contracts shared by replica and open PD simulations."""

import unittest
from dataclasses import replace

from ifsim import (
    Length,
    Model,
    PDConfig,
    PrefixCacheConfig,
    RolePool,
    Tenant,
    TrafficConfig,
    search,
)

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
cfg = TrafficConfig(
    qps=1000,
    arrivals="poisson",
    duration_ms=100,
    warmup_ms=0,
    gpu_hourly=3,
    seeds=[0, 1, 2],
    tenants=[Tenant("a", output=Length(1, 50, 1.1))],
)


def run(pd, scope="pooled", **kwargs):
    opts = {}
    if pd:
        opts = {
            "pd": PDConfig(prefill_device="h100", route_policy="cache_aware"),
            "prefix_cache": PrefixCacheConfig(block_tokens=8, hbm_bytes=16384, shared_tokens=16, topology={}),
        }
    traffic = replace(cfg, slo_scope=scope, role_pool=RolePool(initial="H", mode="static") if pd else None)
    return search(model, 1, batches=[4], traffic=traffic, prompt=32, output=4, **opts, **kwargs)


class LimitsTests(unittest.TestCase):
    def test_pooled_tail_can_hide_a_seed(self):
        for pd in [False, True]:
            (row,) = run(pd, max_task_p99_ms=0.006)
            m = row.metrics
            self.assertLess(m["latency_ms"]["p99"], 0.006)
            self.assertGreater(m["runs"][1]["latency_ms"]["p99"], 0.006)
            self.assertEqual(run(pd, "per_seed", max_task_p99_ms=0.006), [])
            (strict,) = run(pd, "per_seed", max_task_p99_ms=0.01)
            self.assertEqual(
                strict.metrics["search_metrics"]["latency_ms"]["p99"],
                max(x["latency_ms"]["p99"] for x in m["runs"]),
            )

    def test_goodput_and_cost(self):
        for pd in [False, True]:
            (row,) = run(pd, min_task_goodput=1)
            m = row.metrics
            self.assertEqual(run(pd, min_task_goodput=m["good_qps"] + 1), [])
            self.assertEqual(run(pd, "per_seed", min_task_goodput=m["good_qps"]), [])
            self.assertEqual(run(pd, "per_seed", max_cost_per_task=m["cost_per_good_request"]), [])
            self.assertTrue(run(pd, max_cost_per_task=m["cost_per_good_request"]))

    def test_invalid(self):
        for opts in [
            {"scope": "mean"},
            {"min_task_goodput": -1},
            {"min_task_success": 1.1},
            {"max_task_p95_ms": 0},
            {"max_cost_per_task": 0.1, "max_cost_per_request": 0.1},
        ]:
            with self.assertRaises(ValueError):
                run(True, **opts)
