"""Open arrivals drive the same non-draining PP scheduler as continuous requests."""

from ifsim.model.inputs import bind_arrivals
from collections import Counter
from contextvars import ContextVar
from dataclasses import replace
from itertools import pairwise
from math import ceil, inf, isfinite
from types import SimpleNamespace

from .traffic import Replay, TrafficConfig, Worker, aggregate, EPS
from .schedule import Incompatible
from .open_stream import TimedRequest
from .client import ingress, deliver, _active
from ifsim.hardware.device import DEVICES

running = ContextVar("ifsim_fleet", default=None)


class Empty(Exception):
    """A finite queue can drain entirely through admission failures."""


class Fleet(Replay):
    """Own queue admission, clocks and role availability. Compute runs in streaming."""

    def __init__(self, cfg, plan, model, weights, shard, options, seed, arrivals):
        self.prefix = None
        self.original = {r.id: r for _, r in arrivals}
        self.tenants = {r.id: t for t, r in arrivals}
        self.submitted = set()
        self.denied = set()
        self.admitted = {}
        self.running = {}
        self.rate = 0
        self.loading = []
        self.warmed = set()
        self.reset = set()
        self.extra_cards = 0
        self.occupied = set()
        unit = SimpleNamespace(
            model_context=model.context, cache_window=model.window or model.context
        )
        super().__init__(
            cfg,
            plan,
            unit,
            weights,
            shard,
            dict(
                dict(
                    prefill_chunk_size=None,
                    max_num_batched_tokens=None,
                    block=16,
                    target_tpot_ms=None,
                    target_ttft_ms=None,
                ),
                **options,
            ),
            seed,
        )

    def start(self, warm=False):
        w = next(i for i in range(self.cfg.max_replicas) if i not in self.running)
        worker = Worker(
            w,
            self.now + (0 if warm else self.cfg.startup_ms),
            0 if warm else self.weights,
            self.now,
        )
        self.running[w] = worker
        self.peak_workers = max(self.peak_workers, len(self.running))
        if not warm:
            self.scale_counts["starts"] += 1
        self.event("warm" if warm else "start", worker=w, load_start_ms=worker.ready_at)

    def report(self, r, status, **extra):
        self.denied.add(r.id)
        super().report(self.original[r.id], status, met=False, **extra)

    def _scale(self, occupied, demand):
        c = self.cfg
        slots = c.target_slots or self.plan.requests
        needed = min(c.max_replicas, max(c.min_replicas, ceil(demand / slots)))
        while len(self.running) < needed:
            self.start()
        for i, w in sorted(self.running.items(), reverse=True):
            if len(self.running) <= needed:
                break
            if (
                i not in occupied
                and not w.remaining
                and self.now - w.idle_since + EPS >= c.idle_ms
            ):
                if self.prefix:
                    for d in range(i * self.plan.dp, (i + 1) * self.plan.dp):
                        self.prefix.clear(d)
                del self.running[i]
                self.reset.update(range(i * self.plan.dp, (i + 1) * self.plan.dp))
                self.scale_counts["stops"] += 1
                self.event("stop", worker=i)
        self.next_scale = self.now + c.scale_interval_ms

    def _advance(self, now):
        dt = now - self.now
        if dt < 0 or not isfinite(dt):
            raise RuntimeError("invalid pool event")
        self.card_ms += dt * len(self.running) * self.plan.cards
        self.loading_card_ms += (
            dt * sum(bool(w.remaining) for w in self.running.values()) * self.plan.cards
        )
        self.now = now
        for w in self.loading:
            moved = min(w.remaining, dt * self.rate)
            self.loaded += moved
            w.remaining -= moved
            if w.remaining <= self.rate * EPS:
                self.loaded += w.remaining
                w.remaining = 0
                w.idle_since = now
                self.event("ready", worker=w.id)

    def _next_event(self):
        times = [self.next_scale]
        self.warmed = set()
        self.loading = []
        for i, w in self.running.items():
            if w.remaining:
                if w.ready_at > self.now:
                    times.append(w.ready_at)
                else:
                    self.loading.append(w)
            else:
                self.warmed.update(range(i * self.plan.dp, (i + 1) * self.plan.dp))
        if self.loading:
            self.rate = (
                min(
                    self.cfg.storage_gbs / len(self.loading),
                    self.cfg.host_gbs,
                    self.shard,
                )
                * 1e6
            )
            times.extend(self.now + w.remaining / self.rate for w in self.loading)
        times.extend(q[0][2] for q in self.queues.values() if q)
        return min(times)

    def tick(self, now, waiting, active, copying):
        self._advance(now)
        for q in self.queues.values():
            while q and q[0][2] <= now + EPS:
                r = q.popleft()[0]
                self.report(r, "timeout", queue_ms=now - self.original[r.id].arrival_ms)
        for j in waiting:
            r = j.request
            if r.arrival_ms <= now and r.id not in self.submitted:
                self.submitted.add(r.id)
                self.enqueue(self.tenants[r.id], r)
        waiting[:] = [j for j in waiting if j.request.id not in self.denied]
        self.active = Counter(self.owners[k] for k in active)
        occupied = {j.replica // self.plan.dp for j in active.values()}
        occupied.update(e["dst_replica"] // self.plan.dp for _, e in copying)
        for i in self.occupied - occupied:
            self.running[i].idle_since = now
        self.occupied = occupied
        if self.next_scale <= now:
            self._scale(
                occupied,
                len(active) + sum(j.request.arrival_ms <= now for j in waiting),
            )
        self.tags = {r.id: tag for q in self.queues.values() for r, tag, _ in q}
        return self._next_event()

    def order(self, j):
        r = j.request
        t = self.tenants[r.id]
        return (
            r.arrival_ms > self.now,
            0 if j.initial_prediction else 1,
            dict(
                priority=-t.priority, fair=self.tags.get(r.id, inf), fcfs=r.arrival_ms
            )[self.cfg.policy],
            r.arrival_ms,
            int(r.id),
        )

    def select(
        self, j, active, counts, reserved, slots, free, ep_policy, limit, reservation
    ):
        key = j.request.id
        t = self.tenants[key]
        if not j.initial_prediction:
            q = self.queues[t.name]
            if not q or q[0][0].id != key:
                return False
            if (
                t.max_active
                and sum(self.owners[k] == t.name for k in active) >= t.max_active
            ):
                return False
        choices = []
        for d in sorted(self.warmed):
            local = Counter(self.owners[k] for k, v in active.items() if v.replica == d)
            held = sum(
                max(0, u.reserved - local[u.name]) for u in self.cfg.tenants if u != t
            )
            if slots * self.plan.ep - sum(counts[d]) <= held:
                continue
            ranks = range(self.plan.ep) if ep_policy == "least_loaded" else (j.source,)
            for i in ranks:
                if counts[d][i] >= slots:
                    continue
                n = (
                    self.prefix.match(key, d, i)
                    if self.prefix and not j.initial_prediction
                    else 0
                )
                hit = n if self.prefix and self.prefix.cfg.routing else 0
                if limit is not None:
                    cached = n * self.prefix.span if self.prefix else j.cached
                    if reservation(d, cached) + reserved[d][i] > limit:
                        continue
                choices.append(
                    (
                        -hit,
                        counts[d][i],
                        sum(counts[d]),
                        sum(reserved[d]),
                        free[d][0],
                        d,
                        i,
                    )
                )
        if not choices:
            return False
        j.replica, j.source = min(choices)[-2:]
        if self.prefix and not j.initial_prediction:
            j.cached = self.prefix.match(key, j.replica, j.source) * self.prefix.span
        return True

    def accept(self, j):
        k = j.request.id
        if not j.initial_prediction:
            r, tag, _ = self.queues[self.owners[k]].popleft()
            assert r.id == k
            self.virtual = max(self.virtual, tag)
            self.admitted[k] = self.now
            if self.prefix:
                self.prefix.admit(j)
        self.occupied = self.occupied | {j.replica // self.plan.dp}

    def drain(self, end):
        while self.now < end:
            if self.next_scale <= self.now:
                self._scale(set(), 0)
            self._advance(min(end, self._next_event()))

    def statistics(self, x, client, host):
        c = self.cfg
        lo, hi = c.warmup_ms, c.horizon
        if x:
            self.rounds = len(x.timeline)
            self.extra_cards = x.metrics.get("speculation", {}).get(
                "pool_cards", self.extra_cards
            )
            if host:
                deliver({r["id"]: r["token_ms"] for r in x.requests}, client, host)
            for result in x.requests:
                k = result["id"]
                orig = self.original[k]
                r = dict(result, **client[k]) if host else dict(result)
                times = r["token_ms"]
                expired = times[-1] > r.pop("deadline", inf) or r.get("cancelled",False)
                gap = max((b - a for a, b in pairwise(times)), default=0)
                met = (
                    not expired
                    and r["ttft_ms"] <= self.ttft + EPS
                    and gap <= self.gap + EPS
                )
                r.update(
                    status="cancelled" if expired else "completed",
                    output=orig.output,
                    tenant=self.owners[k],
                    seed=self.seed,
                    end_ms=times[-1],
                    max_gap_ms=gap,
                    met=met,
                    queue_ms=r["start_ms"] - orig.arrival_ms,
                    admit_ms=self.admitted[k],
                )
                r["worker"] = r["replica"] // self.plan.dp
                if self.prefix:
                    r["cached_tokens"] = self.prefix.hits[k]
                    r["prefix_pages_written"] = self.prefix.fills[k]*self.prefix.layout.pages
                self.reports.append(r)
                self.emitted += sum(lo <= t < hi for t in times)
            for row in x.timeline:
                if lo <= row["end_ms"] < hi:
                    self.prefilled += sum(
                        l["query"] for l in row["lanes"] if not l["decode"]
                    )
                for e in row["pipeline"]["events"]:
                    a, b = e["start_ms"], e["end_ms"]
                    self.busy += (
                        max(0, min(b, hi) - max(a, lo)) / self.plan.dp / self.plan.pp
                    )
                if c.trace:
                    self.timeline.append(
                        dict(row, kind="round", seed=self.seed, at_ms=row["start_ms"])
                    )
        self.drain(max([hi, self.now] + [r["end_ms"] for r in self.reports]))
        if len(self.reports) != len(self.original):
            raise RuntimeError("open arrival accounting mismatch")
        # Service time, wait area and window backlog include the host queues.
        mid = (lo + hi) / 2
        events = Counter()
        for r in self.reports:
            a, b = r["arrival_ms"], r.get("start_ms", r["end_ms"])
            for i, (left, right) in enumerate(((lo, mid), (mid, hi))):
                self.queue_area[i] += max(0, min(right, b) - max(left, a))
            if b > a:
                events[a] += 1
                events[b] -= 1
            for i, t in enumerate((lo, hi)):
                self.backlog[i] += int(a < t <= r["end_ms"])
        level = 0
        for t, n in sorted(events.items()):
            level += n
            if t < hi:
                self.qmax = max(self.qmax, level)
        self.card_ms += self.extra_cards * self.now
        from .activity import activity, states

        by_role = activity(x, self.plan, self.draft_tp) if x else {}
        self.busy_card_ms = sum(by_role.values())
        states(self.card_ms, self.busy_card_ms, self.loading_card_ms)
        result = self.summary()
        result["busy_by_role"] = by_role
        if self.prefix:
            result["prefix"] = self.prefix.report(
                [r for r in self.reports if lo <= r["arrival_ms"] < hi]
            )
            result["hit_rate"] = result["prefix"]["hit_rate"]
        good = sum(r["met"] for r in self.reports)
        result["cost_per_good_request"] = result["cost"] / good if good else None
        result["draft_cards"] = self.extra_cards
        if x:
            for name in ("pipeline", "speculation", "cuda", "migration", "ep"):
                if name in x.metrics:
                    result[name] = x.metrics[name]
        self.timeline.sort(key=lambda r: r["at_ms"])
        return result


def simulate(model, plan, options, experiment, policy):
    from ifsim.planner.pricing import applied
    applied("elastic")
    from ifsim.planner import predict

    opts = dict(options)
    cfg = opts.pop("traffic")
    if isinstance(cfg, dict):
        cfg = TrafficConfig(**cfg)
    if not isinstance(cfg, TrafficConfig) or cfg.role_pool or cfg.pd_scaling:
        raise ValueError("elastic streaming requires ordinary open traffic")
    if opts.get("requests") is not None or opts.get("closed_loop"):
        raise ValueError("traffic generates its own open arrivals")
    if (
        sum(t.reserved for t in cfg.tenants) > plan.batch * plan.ep
        or (cfg.target_slots or 1) > plan.requests
    ):
        raise Incompatible("tenant reservations or target slots exceed worker capacity")
    exp = dict(experiment or {})
    if set(exp) - {"architecture", "speculation", "pipeline"}:
        raise ValueError("streaming supports architecture, speculation and pipeline")
    pipe = dict(exp.get("pipeline", {}))
    if not pipe.get("streaming", True):
        raise ValueError("elastic replay requires streaming")
    pipe.setdefault("microbatch_size", policy.elastic.microbatch_size or plan.batch)
    exp["pipeline"] = dict(pipe, streaming=True)
    spec = exp.get("speculation")
    if spec and "seeds" in spec:
        raise ValueError("speculation uses traffic.seeds")
    prompt, output = opts.get("prompt", 512), opts.get("output", 128)
    ttl = policy.elastic.timeout_ms
    device = opts.get("device", DEVICES["h100"])
    static = {
        k: v
        for k, v in opts.items()
        if k
        in (
            "device",
            "dtype",
            "kv_dtype",
            "quant",
            "quant_overrides",
            "topology",
            "block",
            "reserve",
            "performance_model",
            "execution_profile",
            "scenario",
            "pp_depths",
        )
    }
    if exp.get("architecture"):
        static["experiment"] = dict(architecture=exp["architecture"])
    marker = _active.set(True)
    try:
        probe = predict(model, replace(plan, batch=1), prompt=1, output=1, **static)
        if not probe.fits:
            raise Incompatible("weights exceed HBM")
        weights = sum(s.weights for s in probe.stages) * plan.cards / plan.pp
        shard = device.bandwidth * weights / max(s.weights for s in probe.stages)
        peak = probe.peak.total
        reports, timeline, runs = [], [], []
        from ifsim.model.draft import pool_cards

        extra = pool_cards(spec["draft_pool"]) if spec and "draft_pool" in spec else 0
        for seed in cfg.seeds:
            from ifsim.planner.pricing import active as audit
            if audit.get():
                audit.get()["arrival_seed"]=seed
            arrivals = bind_arrivals(list(cfg.generate(seed, prompt, output)),seed)
            fleet = Fleet(cfg, plan, model, weights, shard, opts, seed, arrivals)
            fleet.extra_cards = extra
            fleet.draft_tp = ((spec or {}).get("draft_pool") or {}).get("tp", 1)
            if policy.prefix:
                from .hot_prefix import PrefixPool

                if opts.get("cached_tokens") or opts.get("kv_source"):
                    raise ValueError("choose dynamic prefix or preloaded private KV")
                span = opts.get("block", 1) * plan.kv_ranks
                fleet.prefix = PrefixPool(
                    policy.prefix,
                    arrivals,
                    span,
                    opts.get("sliding_window") or model.window,
                    any(z["attention"] == "gdn" for z in exp["architecture"]["layers"])
                    if exp.get("architecture") else model.gdn_layers,
                )
            if spec:
                exp["speculation"] = dict(spec, seed=seed)
            jobs = [
                TimedRequest(
                    r.id,
                    r.prompt,
                    r.output,
                    r.arrival_ms,
                    t.priority,
                    deadline=r.arrival_ms + ttl if ttl else inf,
                )
                for t, r in arrivals
            ]
            client = None
            if policy.host:
                jobs, client = ingress(jobs, policy.host)
            x = None
            if jobs:
                key = running.set(fleet)
                try:
                    p = replace(plan, dp=plan.dp * cfg.max_replicas)
                    x = predict(model, p, **dict(opts, requests=jobs, experiment=exp))
                    peak = max(peak, x.peak_bytes)
                except Empty:
                    pass
                finally:
                    running.reset(key)
            run = fleet.statistics(x, client, policy.host)
            from ifsim.planner.meter import recording
            if recording.get() and x and "speculation" in x.metrics:
                run["speculation"] = x.metrics["speculation"]
            run["peak_bytes"] = max(probe.peak.total, x.peak_bytes if x else 0)
            runs.append(run)
            extra = max(extra, fleet.extra_cards)
            reports.extend(fleet.reports)
            timeline.extend(fleet.timeline)
        result = aggregate(plan, cfg, runs, weights, peak, reports, timeline)
        result.cards += extra
        if policy.prefix:
            total = sum(x["prefix"]["eligible_tokens"] for x in runs)
            result.metrics["hit_rate"] = (
                sum(x["prefix"]["hit_tokens"] for x in runs) / total if total else 0
            )
        result.metrics["integrated"] = policy.describe()
        return result
    finally:
        _active.reset(marker)
