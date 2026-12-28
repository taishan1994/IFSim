"""Causal receding-horizon review with isolated PD event clocks."""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
from math import ceil
from ifsim.hardware.core import dimensions
from ifsim.planner.pricing import active, applied
from .continuous import Request, distribution
from .schedule import Incompatible


@dataclass(frozen=True)
class Control:
    windows: int = 1
    shortlist: int | None = None
    chunks: tuple = ()
    check_all: bool = False
    prior_qps: float = 0.0
    forecast_seed: int = 47471
    queue_weight: float = 1.0
    p99_weight: float = 1.0
    cost_weight: float = 0.0
    sequences: bool = False
    max_sequences: int = 4096

    def __post_init__(self):
        from ifsim.planner.integration import nonnegative

        dimensions(windows=self.windows,max_sequences=self.max_sequences)
        if type(self.sequences) is not bool:
            raise ValueError("sequences must be boolean")
        if self.shortlist is not None:
            dimensions(shortlist=self.shortlist)
        if type(self.check_all) is not bool or type(self.forecast_seed) is not int:
            raise ValueError("invalid control review")
        nonnegative(
            prior_qps=self.prior_qps,
            queue_weight=self.queue_weight,
            p99_weight=self.p99_weight,
            cost_weight=self.cost_weight,
        )
        for n in self.chunks:
            dimensions(chunk=n)
        object.__setattr__(self, "chunks", tuple(dict.fromkeys(self.chunks)))


def index(ctrl):
    return round(ctrl.now / ctrl.cfg.scale_interval_ms)


def apply(ctrl, forced):
    """One action per boundary. A mirror has no access to the outer controller."""
    item = forced.get(index(ctrl))
    if item is not None:
        target, ctrl.chunk = item
        return target


class Review:
    def __init__(self, cfg, model, plan, device, topology, options, requests, agent):
        from .stochastic import AgentConfig

        self.cfg, self.model, self.plan, self.device = cfg, model, plan, device
        self.topology = topology
        self.options = options
        self.actions = {}
        self.records = []
        self.template = [
            Request(**r) if isinstance(r, dict) else r for r in requests or ()
        ]
        self.agent = (
            AgentConfig(**agent) if isinstance(agent, dict) else agent or AgentConfig()
        )
        self.done = set()

    def shape(self, ctrl, t, axis):
        v = (t.prompt, t.output)[axis]
        if type(v) is int:
            return v
        observed = [
            j.req
            for k, j in ctrl.jobs.items()
            if ctrl.owners[k] == t.name and (not axis or k in self.done)
        ]
        if observed:
            return round(
                sum((r.prompt, r.output)[axis] for r in observed) / len(observed)
            )
        return ctrl.shape[axis]

    def length(self, ctrl, r):
        return r.predicted_output or self.shape(ctrl, ctrl.users[ctrl.owners[r.id]], 1)

    def workload(self, ctrl, horizon, future):
        from .snapshots import identity

        # Rebuild the prefix from observations. True output lengths are only
        # revealed for completed roots. Unfinished jobs retain a one-row floor.
        entries = [
            (ctrl.users[ctrl.owners[k]], j.req, j.req.arrival_ms)
            for k, j in ctrl.jobs.items()
        ]
        tenants = list(ctrl.users.values())
        assigned = Counter()
        for i in range(future):
            t = min(tenants, key=lambda x: (assigned[x.name] + 1) / x.share)
            assigned[t.name] += 1
            at = ctrl.now + (i + 0.5) * (horizon - ctrl.now) / future
            entries.append((t, None, at))
        owners, rows, info = {}, [], {}
        if self.template and entries:
            # Regenerate the declared DAG distribution with an independent draw.
            # No realized future branch, retry or cancellation enters the forecast.
            nodes, info, _ = replace(
                self.agent, copies=len(entries), concurrency=1
            ).compile(self.template, self.cfg.forecast_seed)
            for r in nodes:
                t, _, at = entries[int(r.id.split("/", 1)[0])]
                rows.append(
                    replace(
                        r,
                        cache_namespace=identity(t, r.cache_namespace),
                        arrival_ms=0 if r.parents else at,
                    )
                )
                owners[r.id] = t.name
        else:
            for i, (t, r, at) in enumerate(entries):
                if r is None:
                    r = Request(
                        f"future-{i}",
                        self.shape(ctrl, t, 0),
                        self.shape(ctrl, t, 1),
                        at,
                        cache_namespace=identity(t, "default"),
                    )
                elif r.id not in self.done:
                    n = max(self.length(ctrl, r), ctrl.jobs[r.id].generated + 1)
                    r = replace(r, output=min(n, self.model.context - r.prompt))
                owners[r.id] = t.name
                rows.append(r)
        return rows, owners, info

    def evaluate(self, ctrl, horizon, trace, action, future=()):
        from .pd import run_pd

        rows, owners, info = trace
        cfg = replace(ctrl.cfg, duration_ms=horizon, warmup_ms=0, trace=False)
        guest = type(ctrl)(cfg, self.cfg.forecast_seed, dict(owners))
        guest.cfg_p_budget = ctrl.cfg_p_budget
        guest.shape, guest.topology = ctrl.shape, ctrl.topology
        guest.forced = dict(self.actions)
        for offset,item in enumerate((action,*future)):
            guest.forced[index(ctrl)+offset]=item
        from copy import deepcopy
        parent=active.get() or {}
        assumptions={k:deepcopy(parent[k]) for k in ("inputs","templates","assets","anonymous_images","asset_domains","round_work","batches")
                     if k in parent}
        marker = active.set(dict(workers={}, resources={}, service=set(),**assumptions))
        try:
            params = dict(self.options)
            if params.get("_speculation"):
                params["_speculation"] = dict(
                    params["_speculation"], seed=self.cfg.forecast_seed
                )
            stats = run_pd(
                self.model,
                self.plan,
                ctrl.pd,
                self.device,
                self.topology,
                *ctrl.shape,
                rows,
                prefix_cache=ctrl.store.cfg,
                tool_info=info,
                service=guest,
                **params,
            )
        finally:
            active.reset(marker)
        jobs = [r for r in guest.reports if r["end_ms"] >= ctrl.now - 1e-10]
        lat = distribution(
            r["latency_ms"] for r in jobs if r["status"] == "completed"
        ) or dict(p99=None)
        debt = {}
        for name, t in ctrl.users.items():
            cohort = [r for r in jobs if r["tenant"] == name]
            if cohort:
                debt[name] = max(
                    0.0,
                    (t.min_success or 0) * len(cohort)
                    - sum(r.get("met", False) for r in cohort),
                )
        failures = sum(not r.get("met", False) for r in jobs)
        queue = sum(r.get("queue_ms", 0) for r in jobs)
        cost = (
            stats["card_ms"]
            + self.cfg.queue_weight * queue
            + self.cfg.p99_weight * (lat["p99"] or 0)
            + self.cfg.cost_weight * stats["cost"]
        )
        return dict(
            action=action[0],
            chunk=action[1],
            tasks=len(jobs),
            tenant_debt=debt,
            failed=failures,
            queue_ms=queue,
            p99_ms=lat["p99"],
            card_ms=stats["card_ms"],
            loaded_bytes=stats["loaded_bytes"],
            pd_bytes=stats["pd_bytes"],
            tool_stats=stats["tool_stats"],
            cost=stats["cost"],
            peak_bytes=stats["peak_bytes"],
            score=[sum(debt.values()), failures, cost],
        )

    def decide(self, ctrl, fast, choices, counts=None):
        applied("control")
        dt = ctrl.cfg.scale_interval_ms
        horizon = min(ctrl.cfg.horizon, ctrl.now + self.cfg.windows * dt)
        if horizon <= ctrl.now + 1e-10:
            return fast
        if counts is None:
            recent = sum(
                ctrl.now - dt <= j.req.arrival_ms < ctrl.now for j in ctrl.jobs.values()
            )
            rate = recent / dt if ctrl.now else self.cfg.prior_qps / 1000
            count = rate * (horizon - ctrl.now)
        else:
            count = sum(counts[: self.cfg.windows])
            horizon = min(horizon, ctrl.now + len(counts) * dt)
        future = max(0, ceil(count - 1e-10))
        trace = self.workload(ctrl, horizon, future)
        cap = self.options.get("prefill_chunk_size") or self.model.context
        chunks = tuple(
            dict.fromkeys(
                min(cap, ctrl.cfg_p_budget, c) for c in self.cfg.chunks or (cap,)
            )
        )

        def distance(key):
            if isinstance(key, str):
                return (Counter(key) - Counter(fast)).total() + (
                    Counter(fast) - Counter(key)
                ).total()
            return sum(abs(x - y) for x, y in zip(key, fast))

        ranked = sorted(dict.fromkeys([fast, *choices]), key=distance)
        candidates = list(product(ranked, chunks))
        limit = min(len(ranked), self.cfg.shortlist or len(ranked)) * len(chunks)
        depth=max(1,ceil((horizon-ctrl.now)/dt-1e-10)) if self.cfg.sequences else 1
        count=len(candidates)**depth
        trial = candidates if self.cfg.check_all else candidates[:limit]
        if self.cfg.sequences and len(trial)**depth>self.cfg.max_sequences:
            raise Incompatible("control sequence budget exceeded, reduce shortlist or windows")
        allowed=set(candidates[:limit])
        reports = []
        for sequence in product(trial,repeat=depth):
            action=sequence[0]
            try:
                row = self.evaluate(ctrl, horizon, trace, action,sequence[1:])
            except Incompatible as e:
                row = dict(action=action[0], chunk=action[1], rejected=str(e))
            reports.append(dict(row,sequence=sequence,selectable=all(a in allowed for a in sequence)))
        eligible = [r for r in reports if "score" in r]
        best = min(
            (r for r in eligible if r["selectable"]),
            key=lambda r: r["score"],
            default=None,
        )
        if best is None:
            raise Incompatible("all shortlisted control actions failed")
        audit = min(eligible, key=lambda r: r["score"])
        regret = (
            [x - y for x, y in zip(best["score"], audit["score"])]
            if len(reports) == count
            else None
        )
        record = dict(
            at_ms=ctrl.now,
            until_ms=horizon,
            observed=len(ctrl.jobs),
            forecast=future,
            fast=fast,
            selected=best["action"],
            chunk=best["chunk"],
            candidates=reports,
            total=count,sequence=best["sequence"],
            exhaustive=limit == len(candidates),
            regret=regret,
        )
        self.records.append(record)
        self.actions[index(ctrl)] = best["action"], best["chunk"]
        ctrl.chunk = best["chunk"]
        return best["action"]

    def split(self, ctrl, waiting):
        demand = {}
        for side, live in ctrl.live.items():
            queued = [j.req for j in waiting] + [
                r for q in ctrl.queues.values() for r, _, _ in q
            ]
            n = sum(map(len, live)) + sum(
                side == "P" or self.length(ctrl, r) > 1 for r in queued
            )
            if side == "D":
                n -= len(ctrl.moving)
            demand[side] = min(
                len(live), max(ctrl.minimum[side], ceil(n / ctrl.target[side]))
            )
        choices = product(
            *(range(ctrl.minimum[k], len(ctrl.live[k]) + 1) for k in "PD")
        )
        return self.decide(ctrl, (demand["P"], demand["D"]), choices)
