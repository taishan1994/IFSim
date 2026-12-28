"""Seeded Agent workload compiler and independent-run cluster bootstrap."""

from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from math import ceil, isfinite
from random import Random

from ifsim.serving.continuous import Request, distribution
from ifsim.hardware.core import dimensions


def number(x, upper=float("inf")):
    if type(x) not in (int, float) or not isfinite(x) or not 0 <= x <= upper:
        raise ValueError("invalid nonnegative time, price or probability")
    return x


@dataclass(frozen=True)
class Tool:
    delays: list
    failure: float = 0
    retries: int = 0
    backoff_ms: float = 0
    timeout_ms: float | None = None
    cost: float = 0

    def __post_init__(self):
        if not self.delays or not isinstance(self.delays, (list, tuple)):
            raise ValueError("expected tool delay distribution")
        for ms, w in self.delays:
            number(ms)
            if not number(w):
                raise ValueError("nonpositive weight")
        number(self.failure, 1)
        number(self.cost)
        number(self.backoff_ms)
        if self.timeout_ms is not None and not number(self.timeout_ms):
            raise ValueError("timeout must be positive")
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("invalid retry count")

    def run(self, key, limit):
        attempts = []
        start = 0.0
        for i in range(self.retries + 1):
            if start >= limit:
                break
            rng = Random(repr((key, i)))
            duration = rng.choices([x for x, _ in self.delays], [w for _, w in self.delays])[0]
            end = min(start + duration, start + (self.timeout_ms or float("inf")), limit)
            state = "timeout" if end < start + duration else "failed" if rng.random() < self.failure else "ok"
            attempts.append({"start_ms": start, "end_ms": end, "status": state, "cost": self.cost})
            if state == "ok":
                break
            start = end + self.backoff_ms
        return attempts


@dataclass(frozen=True)
class Step:
    probability: float = 1
    group: str = ""
    when: str = "always"
    lower: float = 0
    max_iterations: int = 1
    repeat: float = 0
    tools: dict = field(default_factory=dict)
    quorum: int | None = None
    deadline_ms: float | None = None
    cancel: bool = True
    fallback: bool = False

    def __post_init__(self):
        if self.when not in ("always", "success", "failure"):
            raise ValueError("invalid tool branch condition")
        number(self.probability, 1)
        number(self.lower, 1)
        number(self.repeat, 1)
        dimensions(max_iterations=self.max_iterations)
        if self.lower + self.probability > 1 or not isinstance(self.group, str):
            raise ValueError("invalid branch interval")
        if type(self.cancel) is not bool or type(self.fallback) is not bool:
            raise ValueError("invalid cancellation/fallback")
        if self.deadline_ms is not None and not number(self.deadline_ms):
            raise ValueError("invalid tool group deadline")
        if not isinstance(self.tools, dict):
            raise TypeError("expected tool mapping")
        if self.quorum is not None:
            dimensions(quorum=self.quorum)
            if self.quorum > len(self.tools):
                raise ValueError("quorum exceeds tools")
        if any(not isinstance(k, str) or not k for k in self.tools):
            raise ValueError("expected named tools")
        object.__setattr__(
            self, "tools", {k: v if isinstance(v, Tool) else Tool(**v) for k, v in self.tools.items()}
        )

    def race(self, key):
        limit = self.deadline_ms or float("inf")
        attempts = {k: v.run((key, k), limit) for k, v in self.tools.items()}
        wins = sorted((a[-1]["end_ms"], k) for k, a in attempts.items() if a[-1]["status"] == "ok")
        q = self.quorum or len(attempts)
        ok = len(wins) >= q
        end = (
            wins[q - 1][0]
            if ok
            else max(
                limit
                if len(series) <= self.tools[name].retries and series[-1]["status"] != "ok"
                else series[-1]["end_ms"]
                for name, series in attempts.items()
            )
        )
        for series in attempts.values():
            if self.cancel:
                # Initial calls launch together; no retry can start after cancellation.
                del_from = next(
                    (i for i, a in enumerate(series) if i and a["start_ms"] >= end and a["end_ms"] > end),
                    len(series),
                )
                del series[del_from:]
                if series[-1]["end_ms"] > end:
                    series[-1].update(end_ms=end, status="cancelled")
        return {
            "wait_ms": end,
            "success": ok,
            "winners": [k for _, k in wins[:q]],
            "attempts": attempts,
            "failed_task": not ok and not self.fallback,
        }


@dataclass(frozen=True)
class AgentConfig:
    seeds: tuple[int, ...] = (0,)
    copies: int = 1
    concurrency: int = 1
    steps: dict = field(default_factory=dict)
    bootstrap_samples: int = 400

    def __post_init__(self):
        dimensions(copies=self.copies, concurrency=self.concurrency, bootstrap_samples=self.bootstrap_samples)
        if self.concurrency > self.copies:
            raise ValueError("concurrency exceeds task count")
        if (
            not isinstance(self.seeds, (list, tuple))
            or not self.seeds
            or any(type(x) is not int for x in self.seeds)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("provide distinct integer seeds")
        if not isinstance(self.steps, dict):
            raise TypeError("expected steps mapping")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(
            self, "steps", {k: v if isinstance(v, Step) else Step(**v) for k, v in self.steps.items()}
        )

    def compile(self, requests, seed):
        nodes = {r.id: r for r in requests}
        edges = defaultdict(list)
        degree = {r.id: len(r.parents) for r in requests}
        roots = [r.id for r in requests if not r.parents]
        if len(nodes) != len(requests) or len(roots) != 1 or set(self.steps) - nodes.keys():
            raise ValueError("agent needs one rooted template and known step IDs")
        for r in requests:
            rule = self.steps.get(r.id)
            if (
                rule
                and rule.when != "always"
                and (not r.parents or not self.steps.get(r.parents[0], Step()).tools)
            ):
                raise ValueError("conditional result requires parent tool group")
            if r.arrival_ms:
                raise ValueError("closed-loop templates start at zero; use think_ms for waits")
            if r.id in self.steps and (len(r.parents) != 1 or r.tool_delays):
                raise ValueError("stochastic steps require one parent and use tools instead of tool_delays")
            for p in r.parents:
                if p not in nodes or nodes[p].cache_namespace != r.cache_namespace:
                    raise ValueError("missing or incompatible parent")
                edges[p].append(r.id)
        order = []
        queue = deque(roots)
        while queue:
            k = queue.popleft()
            order.append(k)
            for child in edges[k]:
                degree[child] -= 1
                if degree[child] == 0:
                    queue.append(child)
        if len(order) != len(nodes):
            raise ValueError("cyclic template")
        trace, info, skips = [], {}, []
        for copy in range(self.copies):
            tails = {}
            bypass = set()
            for k in order:
                r = nodes[k]
                step = self.steps.get(k, Step())
                inputs = [p for p in r.parents if p not in bypass] or r.parents
                parents = tuple(dict.fromkeys(tails[p] for p in inputs))
                enabled = True
                if step.when != "always":
                    prev = info.get(parents[0])
                    enabled = (
                        r.parents[0] not in bypass
                        and prev is not None
                        and prev["success"] == (step.when == "success")
                    )
                draw = Random(repr((seed, copy, "branch", step.group or k))).random()
                if not enabled or not step.lower <= draw < step.lower + step.probability:
                    bypass.add(k)
                    tails[k] = parents[0]
                    skips.append([copy, k])
                    continue
                for i in range(step.max_iterations):
                    key = (seed, copy, k, i)
                    label = f"{copy}/{i}/{k}"
                    from ifsim.planner.pricing import active
                    audit = active.get()
                    namespace=r.cache_namespace
                    if audit and audit.get("anonymous_images"):
                        import json
                        namespace=json.dumps([namespace,"copy",copy])
                    if audit and audit.get("inputs"):
                        _, catalog, ends = audit["inputs"]
                        if k in catalog:
                            catalog[label] = catalog[k]
                            ends[label] = ends[k]
                            audit.setdefault("templates", {})[label] = k
                    delays = {tails[p]: v for p, v in (r.tool_delays or {}).items() if p in inputs} or None
                    if step.tools:
                        outcome = step.race(key)
                        info[label] = outcome
                        delays = {parents[0]: [[outcome["wait_ms"], 1]]}
                    trace.append(
                        replace(
                            r,
                            id=label,
                            cache_namespace=namespace,
                            parent_id=None,
                            parent_ids=parents,
                            tool_delays=delays,
                            tool_seed=Random(repr((key, r.tool_seed))).getrandbits(64),
                        )
                    )
                    tails[k] = label
                    parents = (label,)
                    if (step.tools and not outcome["success"]) or Random(
                        repr((key, "repeat"))
                    ).random() >= step.repeat:
                        break
        return trace, info, skips


def pooled(runs):
    t = sum(r["elapsed_ms"] for r in runs)
    n = sum(r["good_tasks"] for r in runs)
    latency = distribution(x for r in runs for x in r["latencies_ms"])
    return {
        "task_count": latency["count"],
        "good_tasks": n,
        "task_latency_ms": latency,
        "task_goodput_rps": n * 1000 / t,
        "task_goodput_tps": sum(r["good_tokens"] for r in runs) * 1000 / t,
        "cost_per_good_task": sum(r["cost"] for r in runs) / n if n else None,
        "success_rate": n / latency["count"],
        "p95_ms": latency["p95"],
        "p99_ms": latency["p99"],
    }


def simulate(agent, requests, **args):
    from ifsim.serving.pd import run_pd

    cfg = agent if isinstance(agent, AgentConfig) else AgentConfig(**agent)
    if not requests or not args.get("prefix_cache"):
        raise ValueError("agent requires a request template and topology-aware cache")
    template = [Request(**r) if isinstance(r, dict) else r for r in requests]
    runs = []
    first = None
    for seed in cfg.seeds:
        trace, info, skips = cfg.compile(template, seed)
        r = run_pd(requests=trace, agent_slots=cfg.concurrency, tool_info=info, **args)
        m = r.metrics
        first = first or r
        runs.append(
            {
                "seed": seed,
                "elapsed_ms": r.elapsed_ms,
                "latencies_ms": [x["latency_ms"] for x in m["tasks"]],
                "good_tasks": m["good_tasks"],
                "good_tokens": sum(x["final_tokens"] for x in m["tasks"] if x["met"]),
                "cost": m["run_cost"] + m["tool_cost"],
                "requests": len(trace),
                "skips": skips,
                "tool_stats": m["tool_stats"],
                "hit_tokens": m["prefix_cache"]["hit_tokens"],
                "prompt_tokens": sum(x["prompt_tokens"] for x in r.requests),
            }
        )
        from ifsim.validation.contracts import capture_run
        capture_run(r,args,runs[-1])
        from ifsim.planner.pool_certificate import capture, task_run
        if capture.get():
            runs[-1].update(task_run(r))
    mc = pooled(runs)
    mc.update(
        concurrency=cfg.concurrency,
        runs=runs,
        hit_rate=sum(x["hit_tokens"] for x in runs) / sum(x["prompt_tokens"] for x in runs),
        ci95={},
    )
    if len(runs) > 1:
        rng = Random(153)
        samples = [pooled(rng.choices(runs, k=len(runs))) for _ in range(cfg.bootstrap_samples)]
        for key in (
            "p95_ms",
            "p99_ms",
            "task_goodput_rps",
            "task_goodput_tps",
            "cost_per_good_task",
            "success_rate",
        ):
            vals = sorted(s[key] for s in samples if s[key] is not None)
            if len(vals) == len(samples):
                mc["ci95"][key] = [vals[ceil(p * len(vals)) - 1] for p in (0.025, 0.975)]
    first.metrics.update(monte_carlo=mc, representative_seed=cfg.seeds[0])
    return first
