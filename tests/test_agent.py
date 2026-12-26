import json
import unittest
from dataclasses import replace

from ifsim import (
    Model,
    PDConfig,
    Plan,
    PrefixCacheConfig,
    Request,
    analyze,
    predict,
    search,
)
from ifsim.agent import AgentGraph

M = Model(128, 2, 8, 2, 16, 256, 512, 4096)
C = PrefixCacheConfig(block_tokens=8, hbm_bytes=2048, dram_bytes=8192, topology={}, trace=True, gpu_hourly=3)


def req(key, t, **kw):
    return Request(key, len(t), 2, token_ids=t, generated_ids=[12, 13], **kw)


def fork():
    return [
        req("p", [0] * 9),
        req("a", [1] * 5, parent_id="p"),
        replace(req("b", [5] * 5, parent_id="p"), generated_ids=[7, 8]),
        req("j", [6] * 3, parent_ids=["a", "b"], tool_delays={"a": [[5, 1]], "b": [[2, 1]]}, think_ms=3),
    ]


class GraphTests(unittest.TestCase):
    def test_join_order(self):
        g = AgentGraph(list(reversed(fork())))
        self.assertEqual(g.nodes["j"].token_ids, (0,) * 9 + (12, 13) + (1,) * 5 + (12, 13, 7, 8, 6, 6, 6))
        self.assertEqual(len(g.members), 1)

    def test_join_release(self):
        r = predict(M, Plan(batch=2), prefix_cache=C, requests=fork())
        a = {x["id"]: x for x in r.requests}
        self.assertAlmostEqual(a["j"]["arrival_ms"], max(a["a"]["end_ms"] + 5, a["b"]["end_ms"] + 2) + 3)
        self.assertEqual([x["parent_id"] for x in r.timeline if x["kind"] == "tool_return"], ["b", "a"])
        self.assertAlmostEqual(r.metrics["task_latency_ms"]["mean"], a["j"]["end_ms"])
        self.assertAlmostEqual(r.metrics["task_goodput_tps"], 2 * r.metrics["task_goodput_rps"])

    def test_discrete_draws(self):
        def delay(i):
            t = fork()
            t[-1] = replace(t[-1], tool_seed=i, tool_delays={"a": [[5, 1], [9, 1]]})
            return AgentGraph(t).delays["a", "j"], AgentGraph(t[::-1]).delays["a", "j"]

        self.assertEqual(set(map(delay, range(50))), {(5, 5), (9, 9)})

    def test_context(self):
        t = fork()
        t[-1] = replace(t[-1], context_limit=10, keep_first=2)
        g = AgentGraph(t)
        self.assertEqual(g.nodes["j"].token_ids, (0, 0, 13, 7, 8, 6, 6, 6))
        self.assertEqual(g.meta["j"]["truncated_tokens"], 15)
        t.append(req("x", [4], parent_id="j"))
        self.assertEqual(AgentGraph(t).nodes["x"].prompt, 11)

    def test_partial_context(self):
        r = Request("p", 20, 2, token_ids=[1] * 12, context_limit=12, keep_first=4)
        self.assertEqual(AgentGraph([r]).roots[0].token_ids, (1,) * 4)
        self.assertEqual(predict(M, prefix_cache=C, requests=[r]).requests[0]["prompt_tokens"], 10)

    def test_bad_fields(self):
        for kw in [
            {"parent_ids": ["x", "x"]},
            {"parent_ids": ["x"], "parent_id": "z"},
            {"tool_delays": {"bad": [[1, 1]]}},
            {"parent_ids": ["x"], "tool_delays": {"x": [[1, 0]]}},
            {"context_limit": 2},
            {"keep_first": 1},
            {"task_budget_ms": -1},
        ]:
            with self.assertRaises(ValueError):
                req("c", [0], **kw)

    def test_bad_graph(self):
        for t in [
            fork()[1:],
            [replace(fork()[0], parent_ids=["j"])] + fork()[1:],
            [fork()[0], replace(fork()[1], cache_namespace="other")],
        ]:
            with self.assertRaises(ValueError):
                predict(M, prefix_cache=C, requests=t)

    def test_multiple_roots(self):
        t = fork()[1:]
        t[:2] = [replace(x, parent_id=None, arrival_ms=i + 1) for i, x in enumerate(t[:2])]
        t.append(req("q", [0], arrival_ms=2))
        r = predict(M, prefix_cache=C, requests=t)
        self.assertEqual(r.metrics["good_tasks"], 2)
        self.assertEqual(r.metrics["tasks"][0]["start_ms"], 1)

    def test_failed_task(self):
        t = fork()
        t[-1] = replace(t[-1], task_budget_ms=1)
        r = predict(M, prefix_cache=C, requests=t)
        self.assertEqual(r.metrics["good_tasks"], 0)
        self.assertTrue(r.joint_slo["met"])
        self.assertIsNone(r.metrics["cost_per_good_task"])
        self.assertEqual(search(M, 1, batches=[1], requests=t, prefix_cache=C, objective="task_goodput"), [])

    def test_slo_propagates(self):
        t = fork()
        t[1] = replace(t[1], ttft_budget_ms=1e-8)
        r = predict(M, prefix_cache=C, requests=t)
        self.assertEqual(r.metrics["tasks"][0]["missed_ids"], ["a"])
        self.assertEqual(r.metrics["task_goodput_rps"], 0)

    def test_future_eviction(self):
        t = [req(str(i), [v] * 9, arrival_ms=i) for i, v in enumerate([1, 2, 1])]
        for policy, hit in [("lru", 0), ("future", 8)]:
            cfg = replace(C, policy=policy, dram_bytes=0)
            r = predict(M, prefix_cache=cfg, requests=t)
            self.assertEqual(r.requests[-1]["cache_hit_tokens"], hit)

    def test_tool_prefetch(self):
        t = [req("x", [3] * 16), req("z", [4], parent_id="x", think_ms=10, context_limit=12, keep_first=8)]
        r = predict(M, prefix_cache=replace(C, prefetch_policy="future"), requests=t)
        p = next(x for x in r.timeline if x["kind"] == "cache_prefetch")
        self.assertLess(p["end_ms"], r.requests[-1]["arrival_ms"])
        self.assertEqual(r.requests[-1]["cache_tiers"], {"hbm": 8})
        self.assertEqual(r.metrics["prefix_cache"]["prefetch_bytes"], 2048)
        self.assertEqual(r.requests[-1]["cache_fetch_ms"], 0)

    def test_expensive_prefetch(self):
        t = [req("x", [3] * 16), req("z", [4], parent_id="x", think_ms=0.001, context_limit=12, keep_first=8)]
        cfg = replace(C, topology={"pcie_gbs": 0.001}, prefetch_policy="future")
        self.assertEqual(
            predict(M, prefix_cache=cfg, requests=t).metrics["prefix_cache"]["prefetch_blocks"], 0
        )

    def test_closed_loop_origin(self):
        r = predict(M, pd=PDConfig(request_count=3, concurrency=1), prompt=9, output=2, prefix_cache=C)
        self.assertGreater(r.metrics["tasks"][1]["start_ms"], 0)
        self.assertAlmostEqual(r.metrics["task_latency_ms"]["mean"], r.metrics["latency_ms"]["mean"])

    def test_cost(self):
        r = predict(M, pd=PDConfig(prefill_hourly=5, decode_hourly=3), requests=fork(), prefix_cache=C)
        self.assertAlmostEqual(
            r.metrics["cost_per_good_task"], r.metrics["task_latency_ms"]["max"] * 8 / 3600000
        )

    def test_search(self):
        opts = {"batches": [1, 2], "requests": fork(), "prefix_cache": C}
        for objective in ("task_latency", "task_cost", "task_goodput"):
            rows = search(M, 1, objective=objective, **opts)
            self.assertEqual(len(rows), 2)
            self.assertLessEqual(
                rows[0].metrics["task_latency_ms"]["p95"], rows[1].metrics["task_latency_ms"]["p95"]
            )
        for kw in [{"max_task_ms": 2}, {"max_cost_per_task": 1e-10}, {"min_task_goodput": 2000}]:
            self.assertEqual(search(M, 1, objective="task_goodput", **opts, **kw), [])
        json.dumps(analyze(M, prefix_cache=C, requests=fork()), allow_nan=False)

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            PrefixCacheConfig(policy="future")
        with self.assertRaises(ValueError):
            search(
                M,
                1,
                requests=fork(),
                prefix_cache=replace(C, gpu_hourly=0),
                objective="task_cost",
                batches=[1],
            )
