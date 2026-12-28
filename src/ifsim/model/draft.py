"""Independent BF16 proposer colocated on each last-stage TP group."""

from math import ceil

from ifsim.model.schema import Model
from ifsim.distributed.plan import Plan
from ifsim.serving.continuous import Lane
from ifsim.serving.schedule import Incompatible


def pool_cards(pool):
    from ifsim.hardware.core import dimensions

    if not isinstance(pool, dict) or set(pool) - {
        "workers",
        "min_workers",
        "startup_ms",
        "idle_ms",
        "shared_gbps",
        "dynamic_kv",
        "max_pages",
        "tp",
        "device",
        "link_gbps",
        "latency_us",
    }:
        raise ValueError("invalid draft_pool")
    w, tp = pool.get("workers", 1), pool.get("tp", 1)
    dimensions(workers=w, tp=tp)
    return w * tp


class Draft:
    def __init__(
        self, model, plan, device, target, block, requests, pool=None, *, resources=None
    ):
        from ifsim.serving.pd import KERNEL_ENGINE
        from ..planner import predict

        self.model = Model(**model) if isinstance(model, dict) else model
        if not isinstance(self.model, Model) or self.model.vocab != target.vocab:
            raise ValueError("draft vocabulary mismatch")
        if any(
            (r["prompt"] + r["output"] if isinstance(r, dict) else r.prompt + r.output)
            > self.model.context
            for r in requests
        ):
            raise Incompatible("draft context too short")
        self.cards = 0
        self.events = []
        self.sent = {}
        self.path_calendar = []
        self.allocated = {}
        self.dynamic = False
        self.block = block
        if pool is not None:
            from math import isfinite

            from ifsim.hardware.device import DEVICES

            self.cards = pool_cards(pool)
            self.free = [0.0] * pool.get("workers", 1)
            from ifsim.hardware.core import dimensions

            self.minimum = pool.get("min_workers", len(self.free))
            self.live = self.minimum
            self.idle = pool.get("idle_ms", 1000)
            self.startup = pool.get("startup_ms", 0)
            self.shared = pool.get("shared_gbps")
            self.dynamic = pool.get("dynamic_kv", False)
            self.cap = pool.get("max_pages")
            dimensions(min_workers=self.minimum)
            if self.cap is not None:
                dimensions(max_pages=self.cap)
                self.dynamic = True
            if (
                self.minimum > len(self.free)
                or type(self.dynamic) != bool
                or any(not isfinite(x) or x < 0 for x in [self.startup, self.idle])
                or (
                    self.shared is not None
                    and (not isfinite(self.shared) or self.shared <= 0)
                )
            ):
                raise ValueError("invalid elastic draft settings")
            self.links = []
            self.speed = pool.get("link_gbps", 50)
            self.delay = pool.get("latency_us", 0)
            if (
                not isfinite(self.speed)
                or self.speed <= 0
                or not isfinite(self.delay)
                or self.delay < 0
            ):
                raise ValueError("invalid pool link")
            name = pool.get("device")
            if name is not None:
                if name not in DEVICES:
                    raise ValueError("unknown draft device")
                device = DEVICES[name]
            plan = Plan(tp=pool.get("tp", 1), batch=plan.requests)
        options = {}
        if resources and resources.profile and resources.device == device:
            options = dict(
                performance_model="scenario",
                execution_profile=resources.profile,
                scenario=resources.scenario,
            )
        from ifsim.planner.pricing import active
        audit = active.get() or {}
        inputs = audit.pop("inputs", None)
        try:
            self.engine = predict(
                self.model, Plan(tp=plan.tp, batch=plan.batch), device=device,
                requests=KERNEL_ENGINE, **options, reserve=0, block=block)
        finally:
            if inputs is not None:
                audit["inputs"] = inputs
        self.prefix = {}
        self.limit = min(target.context, self.model.context)
        self.pages = plan.batch * ceil(self.limit / block)
        if self.dynamic:
            self.pages = 0
            self.memory = 0
            return
        # Dedicated cache and conservative prompt workspace for all resident slots.
        peak = self.price(
            [Lane(str(i), 0, self.limit, False, 1, 0) for i in range(plan.batch)]
        )
        self.memory = peak["peak_bytes"]

    def price(self, lanes):
        cost = self.engine([(lanes, self.pages, 0)], 0, "ring")
        if not cost or (
            not self.dynamic
            and hasattr(self, "memory")
            and cost["peak_bytes"] > self.memory
        ):
            raise Incompatible("independent draft exceeds reserved memory")
        if self.dynamic:
            self.memory = max(self.memory, cost["peak_bytes"])
        return cost

    def release(self, key):
        self.allocated.pop(key, None)
        self.prefix.pop(key, None)
        self.sent.pop(key, None)

    def transfer(self, start, size, kind="draft_tx", src=0, dst=0, dma=None):
        t = start + self.delay / 1000
        rate = min(self.speed, self.shared or self.speed)
        duration = size / (rate * 1e6)
        from ifsim.planner.integration import current
        from ifsim.distributed.paths import path
        route = path(current().network if current() else None, kind, src, dst)
        if route and size:
            from ifsim.planner.pricing import applied
            from ifsim.distributed.dma import Engines
            from types import SimpleNamespace
            applied("paths")
            rate = min(rate, *(gbs for _, gbs in route))
            duration = size / (rate * 1e6)
            use = {k: rate/gbs for k,gbs in route}
            if self.shared:
                use["draft/shared"] = 1.
            book = Engines(None, SimpleNamespace(contention="full", max_inflight=1), None)
            book.reserved = list(dma.windows) if getattr(dma, "timeline", None) else self.path_calendar
            end, segments = book.price(t, duration, use)
            if getattr(dma, "timeline", None):
                dma.windows = (*dma.windows, *segments)
            else:
                self.path_calendar.extend(segments)
            return end, dict(start_ms=t, end_ms=end, bytes=size, wait_ms=max(0., end-t-duration),
                             path_bytes={k: size for k,_ in route}, segments=segments)
        if self.shared:
            for a, b in sorted(self.links):
                if t + duration <= a:
                    break
                t = max(t, b)
            self.links.append((t, t + duration))
        return t + duration, {
            "start_ms": t,
            "end_ms": t + duration,
            "bytes": size,
            "wait_ms": max(0, t - start - self.delay / 1000),
        }

    def run(self, ranks, jobs, depths, d, stage, dma, start, tree):
        t = start
        passes = []
        for level in range(max(depths.values())):
            service = 0
            traffic = []
            rows = {}
            programs = []
            for rank, group in enumerate(ranks):
                lanes = []
                for key in group:
                    if level >= depths[key]:
                        continue
                    j = jobs[key]
                    owner = (d, rank, j.preemptions, j.migrations)
                    old, valid = self.prefix.get(key, (None, 0))
                    h = min(valid, j.context) if old == owner else 0
                    q = j.context + 1 - h
                    if level:
                        h = j.context + 1 + sum(tree[key][: level - 1])
                        q = tree[key][level - 1]
                    rows[key] = q
                    lanes.append(Lane(key, h, q, q == 1, q if level else 1, 0))
                    self.prefix[key] = (owner, j.context + level + 1)
                size = link = 0
                if lanes:
                    self.engine.replica = d
                    cost = self.price(lanes)
                    if "_cache_pending" in cost and not getattr(self,"trial",False):
                        from ifsim.hardware.cache_state import commit
                        commit(cost)
                    service = max(service, cost["ms"])
                    work = cost["work"]
                    size = work["hbm_bytes"]
                    link = work.get("link_bytes", 0) + work.get("intra_bytes", 0)
                programs.append(cost["_program"] if lanes else [])
                traffic.append([(0, 0, 0)] * stage + [(size, link, 0)])
            end, segments = t + service, []
            if dma:
                end, segments = dma.stage(d, stage, t, service, traffic)
                dma.reserved.extend(segments)
            passes.append(
                {
                    "start_ms": t,
                    "end_ms": end,
                    "service_ms": service,
                    "segments": segments,
                    "rows": rows,
                }
            )
            t = end
            if dma and dma.kernel_mode:
                from ..execution_engine.kernel import price

                adjusted = [
                    [(stage, l, k) for _, l, k in program] for program in programs
                ]
                passes[-1]["_slices"] = price(adjusted, stage, dma, d)
        return t, passes

    def dispatch(self, jobs, depths, now, tree, dma=None, source=0):
        self.links = [x for x in self.links if x[1] > now]
        while self.live > self.minimum and self.free[self.live - 1] + self.idle <= now:
            self.live -= 1
            for k, (owner, _) in list(self.prefix.items()):
                if owner[0] == self.live:
                    self.release(k)
            self.events.append({"time_ms": now, "active": self.live, "action": "stop"})
        groups = [[] for _ in self.free]
        for key in depths:
            owner = self.prefix.get(key, (None,))[0]
            if (
                not owner
                and self.live < len(groups)
                and all(groups[i] or self.free[i] > now for i in range(self.live))
            ):
                self.free[self.live] = now + self.startup
                self.live += 1
                self.events.append(
                    {"time_ms": now, "active": self.live, "action": "start"}
                )
            worker = (
                owner[0]
                if owner
                else min(range(self.live), key=lambda i: (len(groups[i]), self.free[i]))
            )
            groups[worker].append(key)
        events = []
        for i, g in enumerate(groups):
            if not g:
                continue
            start = max(now, self.free[i])
            sent = received = 0
            for key in g:
                j = jobs[key]
                pos = j.context + 1
                prev = self.sent.get(key, (None, 0))
                generation = (j.preemptions, j.migrations)
                sent += 4 * (pos - (prev[1] if prev[0] == generation else 0))
                self.sent[key] = (generation, pos)
                received += 4 * sum(tree[key][: depths[key]])
            if self.dynamic:
                for key in g:
                    self.allocated[key] = (
                        i,
                        ceil(
                            (jobs[key].context + 1 + sum(tree[key][: depths[key] - 1]))
                            / self.block
                        ),
                    )
                self.pages = sum(n for w, n in self.allocated.values() if w == i)
                if self.cap and self.pages > self.cap:
                    raise Incompatible("draft pool KV pages exhausted")
            compute, tx = self.transfer(start, sent, "draft_tx", source, i, dma)
            finish, passes = self.run(
                [g], jobs, {key: depths[key] for key in g}, i, 0, None, compute, tree
            )
            end, rx = self.transfer(finish, received, "draft_rx", i, source, dma)
            self.free[i] = end
            events.append(
                {
                    "worker": i,
                    "ids": g,
                    "start_ms": start,
                    "end_ms": end,
                    "queue_ms": start - now,
                    "pages": self.pages,
                    "transfers": [tx, rx],
                    "input_bytes": sent,
                    "output_bytes": received,
                    "compute_ms": finish - compute,
                    "passes": passes,
                }
            )
        return events
