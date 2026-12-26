import json
import unittest
from dataclasses import replace

from ifsim import (
    AgentConfig,
    Model,
    PrefixCacheConfig,
    Request,
    Step,
    Tool,
    analyze,
    predict,
    search,
)
from ifsim.stochastic import pooled

m = Model(128, 2, 8, 2, 16, 256, 512, 4096)
cache = PrefixCacheConfig(
    block_tokens=8,
    hbm_bytes=2048,
    dram_bytes=8192,
    topology={},
    gpu_hourly=3,
    policy="online",
    prefetch_policy="online",
)
trace = [
    Request("r", 16, 2, token_ids=[0] * 16, generated_ids=[1, 2]),
    Request("s", 1, 2, parent_id="r", think_ms=1, token_ids=[2], generated_ids=[3, 4]),
    Request("end", 1, 2, parent_id="s", token_ids=[2]),
]
a = AgentConfig(
    copies=4,
    concurrency=2,
    seeds=[1, 2],
    steps={
        "s": {
            "repeat": 0.5,
            "max_iterations": 3,
            "tools": {"a": {"delays": [[1, 1]]}, "b": {"delays": [[5, 1]]}},
            "quorum": 1,
        }
    },
)
opts = {"requests": trace, "prefix_cache": cache, "agent": a}


class RaceTests(unittest.TestCase):
    def test_retry(self):
        t = Tool([[4, 1]], failure=1, retries=2, backoff_ms=3)
        r = Step(tools={"a": t}).race(0)
        self.assertEqual(r["wait_ms"], 18)
        self.assertTrue(r["failed_task"])
        self.assertEqual(len(r["attempts"]["a"]), 3)

    def test_timeout(self):
        t = Tool([[10, 1]], timeout_ms=3, retries=3, backoff_ms=2)
        r = Step(tools={"a": t}, deadline_ms=9).race(0)
        self.assertEqual(r["wait_ms"], 9)
        self.assertEqual([x["status"] for x in r["attempts"]["a"]], ["timeout", "timeout"])

    def test_cancel(self):
        tools = {"a": Tool([[2, 1]]), "b": Tool([[20, 1]], failure=1, retries=3)}
        r = Step(tools=tools, quorum=1).race(0)
        self.assertEqual(r["winners"], ["a"])
        self.assertEqual(r["wait_ms"], 2)
        self.assertEqual(len(r["attempts"]["b"]), 1)
        self.assertEqual(r["attempts"]["b"][0]["status"], "cancelled")
        self.assertEqual(r["attempts"]["b"][0]["end_ms"], 2)
        self.assertEqual(len(Step(tools=tools, quorum=1, cancel=False).race(0)["attempts"]["b"]), 4)

    def test_quorum(self):
        tools = {k: Tool([[v, 1]]) for k, v in zip("abc", [3, 7, 5])}
        r = Step(tools=tools, quorum=2).race(0)
        self.assertEqual(r["winners"], ["a", "c"])
        self.assertEqual(r["wait_ms"], 5)

    def test_cancel_during_backoff(self):
        tools = {"a": Tool([[3, 1]]), "b": Tool([[1, 1]], failure=1, retries=2, backoff_ms=4)}
        self.assertEqual(len(Step(tools=tools, quorum=1).race(0)["attempts"]["b"]), 1)

    def test_group_timeout(self):
        step = Step(tools={"a": Tool([[100, 1]])}, deadline_ms=1)
        self.assertTrue(step.race(0)["failed_task"])
        self.assertFalse(replace(step, fallback=True).race(0)["failed_task"])


class CompileTests(unittest.TestCase):
    def test_skipped(self):
        cfg = AgentConfig(steps={"s": Step(probability=0)})
        rows, info, skipped = cfg.compile(trace, 0)
        self.assertEqual(rows[-1].parents, (rows[0].id,))
        self.assertEqual(skipped, [[0, "s"]])
        self.assertFalse(info)

    def test_repeat(self):
        cfg = AgentConfig(steps={"s": Step(max_iterations=4, repeat=1)})
        rows, _, _ = cfg.compile(trace, 0)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[-1].parents, (rows[-2].id,))
        r = predict(m, **dict(opts, agent=cfg))
        self.assertEqual(r.requests[-1]["prompt_tokens"], 31)

    def test_conditional(self):
        cfg = AgentConfig(
            steps={"s": Step(tools={"x": Tool([[3, 1]], failure=1, cost=0.1)}), "end": Step(when="failure")}
        )
        r = predict(m, **dict(opts, agent=cfg))
        self.assertEqual(len(r.requests), 3)
        self.assertEqual(r.metrics["good_tasks"], 0)
        self.assertEqual(r.metrics["tool_cost"], 0.1)
        self.assertIsNone(r.metrics["monte_carlo"]["cost_per_good_task"])

    def test_exclusive(self):
        dag = trace[:2] + [
            replace(trace[1], id="b"),
            replace(trace[2], parent_id=None, parent_ids=["s", "b"]),
        ]
        cfg = AgentConfig(
            steps={"s": Step(group="g", probability=0.5), "b": Step(group="g", lower=0.5, probability=0.5)}
        )
        for i in range(12):
            t, _, _ = cfg.compile(dag, i)
            self.assertEqual(len(t), 3)
            self.assertEqual(t[-1].parents, (t[1].id,))

    def test_invalid(self):
        for fn in [
            lambda: AgentConfig(seeds=[0, 0]),
            lambda: Tool([[1, 0]]),
            lambda: Step(quorum=1),
            lambda: Step(repeat=1.1),
            lambda: AgentConfig(copies=1, concurrency=2),
            lambda: PrefixCacheConfig(topology={}, policy="future", prefetch_policy="online"),
            lambda: predict(m, agent=a, requests=trace),
        ]:
            with self.assertRaises(ValueError):
                fn()


class ReplayTests(unittest.TestCase):
    def test_attempt_trace(self):
        r = predict(m, **dict(opts, prefix_cache=replace(cache, trace=True)))
        attempts = [x for x in r.timeline if x["kind"] == "tool_attempt"]
        parent = next(x for x in r.requests if x["id"] == attempts[0]["parent_id"])
        self.assertAlmostEqual(attempts[0]["start_ms"], parent["end_ms"])
        self.assertTrue(any(x["status"] == "cancelled" for x in attempts))
        self.assertAlmostEqual(
            sum(x["end_ms"] - x["start_ms"] for x in attempts), r.metrics["tool_stats"]["busy_ms"]
        )

    def test_online_causality(self):
        # Swapping an unseen tail cannot influence the released parent window.
        cfg = replace(cache, trace=True, history_alpha=0.5)
        outputs = []
        for suffix in (0, 9):
            future = Request("other", 16, 2, token_ids=[suffix] * 16, arrival_ms=10)
            r = predict(m, requests=trace[:2] + [future], prefix_cache=cfg)
            outputs.append(
                [
                    (x["kind"], x["node"], x["start_ms"])
                    for x in r.timeline
                    if x["kind"].startswith("cache_") and x["start_ms"] < 1
                ]
            )
        self.assertEqual(outputs[0], outputs[1])
        self.assertTrue(any(k == "cache_prefetch" for k, _, _ in outputs[0]))

    def test_mixed_success(self):
        cfg = AgentConfig(
            seeds=list(range(12)), steps={"s": Step(tools={"api": Tool([[1, 1]], failure=0.5, cost=0.02)})}
        )
        r = predict(m, **dict(opts, agent=cfg))
        mc = r.metrics["monte_carlo"]
        self.assertTrue(0 < mc["success_rate"] < 1)
        self.assertAlmostEqual(
            mc["cost_per_good_task"], sum(x["cost"] for x in mc["runs"]) / mc["good_tasks"]
        )
        self.assertEqual(
            search(m, 1, **dict(opts, agent=cfg), batches=[1], objective="task_goodput", min_task_success=1),
            [],
        )

    def test_slots(self):
        r = predict(m, **opts)
        self.assertEqual(r.metrics["tasks"][2]["start_ms"], min(x["end_ms"] for x in r.metrics["tasks"][:2]))
        self.assertEqual(r.metrics["prefix_cache"]["history_requests"], len(r.requests))
        self.assertEqual(r.metrics["monte_carlo"]["task_count"], 8)
        self.assertEqual(r.metrics["tool_stats"]["cancelled"], r.metrics["tool_stats"]["ok"])

    def test_pool(self):
        runs = [
            {"elapsed_ms": t, "good_tasks": 1, "good_tokens": 2, "cost": c, "latencies_ms": [t]}
            for t, c in [(1, 3), (9, 2)]
        ]
        self.assertEqual(pooled(runs)["task_goodput_rps"], 200)
        self.assertEqual(pooled(runs)["cost_per_good_task"], 2.5)
        self.assertEqual(pooled(runs)["p99_ms"], 9)

    def test_bootstrap(self):
        x = predict(m, **opts).metrics["monte_carlo"]
        y = analyze(m, **opts)["prediction"]["metrics"]["monte_carlo"]
        json.dumps(y, allow_nan=False)
        self.assertEqual(x, y)
        self.assertEqual(x["ci95"]["success_rate"], [1, 1])
        self.assertFalse(predict(m, **dict(opts, agent=replace(a, seeds=[1]))).metrics["monte_carlo"]["ci95"])

    def test_upper_bound(self):
        cfg = AgentConfig(
            copies=10, seeds=list(range(12)), steps={"s": Step(tools={"x": Tool([[1, 99], [10, 1]])})}
        )
        args = dict(opts, agent=cfg, batches=[1], objective="task_concurrency", task_tail_bound="upper95")
        row = search(m, 1, **args)[0]
        upper = row.metrics["monte_carlo"]["ci95"]["p99_ms"][1]
        self.assertEqual(row.metrics["search_options"]["checked_p99_ms"], upper)
        self.assertEqual(search(m, 1, max_task_p99_ms=upper - 0.01, **args), [])
        with self.assertRaises(ValueError):
            search(m, 1, **dict(args, agent=replace(cfg, seeds=[1])))

    def test_search(self):
        args = dict(opts, objective="task_concurrency", task_concurrencies=[1, 2, 4], batches=[1])
        rows = search(m, 1, **args)
        self.assertEqual([r.metrics["monte_carlo"]["concurrency"] for r in rows], [4, 2, 1])
        for k in ("max_task_p95_ms", "max_task_p99_ms"):
            self.assertEqual(search(m, 1, **args, **{k: 0.01}), [])
        runs = [r.metrics["monte_carlo"]["runs"] for r in rows]
        self.assertEqual([x["requests"] for x in runs[0]], [x["requests"] for x in runs[-1]])

    def test_offline_online_separate(self):
        cfg = replace(cache, policy="online", prefetch_policy="fifo")
        requests = [replace(trace[0], id=str(i), arrival_ms=i) for i in range(4)]
        r = predict(m, requests=requests, prefix_cache=cfg)
        self.assertEqual(r.metrics["prefix_cache"]["history_requests"], 4)
        self.assertEqual(r.metrics["prefix_cache"]["history_blocks"], 1)
