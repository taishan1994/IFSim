"""Offline DAG replay. Tool draws are stable across candidate deployments."""

from collections import defaultdict, deque
from dataclasses import replace
from random import Random

from ifsim.serving.continuous import distribution


class AgentGraph:
    def __init__(self, requests):
        self.edges = defaultdict(list)
        self.roots = []
        self.trace = []
        self.members = defaultdict(list)
        self.returns = defaultdict(dict)
        self.meta = {}
        self.delays = {}
        self.tool_info = {}
        degree = {}
        groups = {r.id: r.id for r in requests}

        def root(k):
            while groups[k] != k:
                groups[k] = groups[groups[k]]
                k = groups[k]
            return k

        for r in requests:
            degree[r.id] = len(r.parents)
            if not r.parents:
                self.roots.append(r)
            for p in r.parents:
                if p not in groups:
                    raise ValueError("missing turn parent")
                groups[root(r.id)] = root(p)
                self.edges[p].append(r.id)
                options = (r.tool_delays or {}).get(p, [(0, 1)])
                rng = Random(repr((r.tool_seed, p, r.id)))
                self.delays[p, r.id] = rng.choices([x for x, _ in options], [w for _, w in options])[0]

        self.nodes = {r.id: r for r in requests}
        queue = deque(r.id for r in self.roots)
        while queue:
            k = queue.popleft()
            r = self.nodes[k]
            # The first parent carries history. Other branches contribute outputs once.
            ids = ()
            for i, p in enumerate(r.parents):
                parent = self.nodes[p]
                if parent.cache_namespace != r.cache_namespace:
                    raise ValueError("parent and child must share a cache namespace")
                if parent.generated_ids is None or (i == 0 and len(parent.token_ids or ()) != parent.prompt):
                    raise ValueError("missing parent prompt or generated IDs")
                if i == 0:
                    ids = parent.token_ids
                ids += parent.generated_ids
            raw = len(ids) + r.prompt
            known = ids + (r.token_ids or ())
            length = min(raw, r.context_limit - r.output) if r.context_limit else raw
            if length < raw:
                known = known[: r.keep_first] + known[raw - length + r.keep_first :]
            if r.parents or length < raw:
                r = replace(r, prompt=length, token_ids=known)
            self.nodes[k] = r
            self.trace.append(r)
            self.members[root(k)].append(r)
            self.meta[k] = {
                "parent_ids": list(r.parents),
                "raw_prompt_tokens": raw,
                "truncated_tokens": raw - length,
                "tool_returns_ms": {},
                "tool_delays_ms": {p: self.delays[p, k] for p in r.parents},
            }
            for child in self.edges[k]:
                degree[child] -= 1
                if not degree[child]:
                    queue.append(child)
        if len(self.trace) != len(requests):
            raise ValueError("cyclic turn dependency")
        self.roots = [self.nodes[r.id] for r in self.roots]

    def complete(self, parent, now):
        for key in self.edges[parent]:
            r = self.nodes[key]
            times = self.returns[key]
            times[parent] = now + self.delays[parent, key]
            if len(times) == len(r.parents):
                arrival = max(r.arrival_ms, max(times.values()) + r.think_ms)
                self.meta[key].update(
                    tool_returns_ms=dict(times), join_wait_ms=max(times.values()) - min(times.values())
                )
                yield r, arrival

    def summarize(self, reports, missed, elapsed, cost):
        rows = {x["id"]: x for x in reports}
        tasks = []
        stats = defaultdict(int)
        for k, group in self.tool_info.items():
            rows[k]["tool_group"] = group
            stats["failed_groups"] += int(not group["success"])
            for attempts in group["attempts"].values():
                stats["retries"] += len(attempts) - 1
                for a in attempts:
                    stats[a["status"]] += 1
                    stats["busy_ms"] += a["end_ms"] - a["start_ms"]
                    stats["cost"] += a["cost"]
        cost += stats["cost"]
        for nodes in self.members.values():
            ids = [r.id for r in nodes]
            start = min(rows[r.id]["arrival_ms"] for r in nodes if not r.parents)
            end = max(rows[k]["end_ms"] for k in ids)
            budget = min((r.task_budget_ms for r in nodes if r.task_budget_ms), default=None)
            failed = sorted(missed.intersection(ids))
            errors = [k for k in ids if self.tool_info.get(k, {}).get("failed_task")]
            over = budget is not None and end - start > budget + 1e-10
            leaves = [r for r in nodes if not self.edges[r.id]]
            for k in ids:
                rows[k].update(self.meta[k], task_id=ids[0])
            tasks.append(
                {
                    "id": ids[0],
                    "nodes": ids,
                    "start_ms": start,
                    "end_ms": end,
                    "latency_ms": end - start,
                    "budget_ms": budget,
                    "deadline_missed": over,
                    "missed_ids": failed,
                    "failed_tools": errors,
                    "met": not failed and not over and not errors,
                    "final_tokens": sum(r.output for r in leaves),
                }
            )
        good = [t for t in tasks if t["met"]]
        return {
            "tasks": tasks,
            "tool_stats": dict(stats),
            "tool_cost": stats["cost"],
            "task_count": len(tasks),
            "good_tasks": len(good),
            "task_latency_ms": distribution(t["latency_ms"] for t in tasks),
            "task_goodput_rps": 1000 * len(good) / elapsed,
            "task_goodput_tps": 1000 * sum(t["final_tokens"] for t in good) / elapsed,
            "cost_per_good_task": cost / len(good) if good else None,
        }
