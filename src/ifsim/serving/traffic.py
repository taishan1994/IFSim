"""Open-loop multi-tenant inference traffic on the Planner's mixed-round clock."""

from collections import Counter, deque
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import product
from math import ceil, inf, isfinite
from random import Random

from ifsim.distributed.plan import Plan
from ifsim.serving.continuous import Job, Request, distribution
from ifsim.hardware.core import dimensions, positive
from ifsim.serving.mpc import MPCConfig
from ifsim.serving.pd import Compute
from ifsim.serving.schedule import Incompatible

EPS = 1e-9
fine_event_overhead = ContextVar("ifsim_fine_event_overhead", default=None)


def bounded(x, high=inf):
    if type(x) not in (int, float) or not isfinite(x) or not 0 <= x <= high:
        raise ValueError("expected finite nonnegative value")


@dataclass(frozen=True)
class Length:
    minimum: int
    maximum: int
    alpha: float = 1.5

    def __post_init__(self):
        dimensions(minimum=self.minimum, maximum=self.maximum)
        positive(alpha=self.alpha)
        if self.minimum > self.maximum:
            raise ValueError("inverted length bounds")

    def sample(self, rng):
        # Discretize a Pareto conditioned on [minimum, maximum+1).
        mass = 1 - (self.minimum / (self.maximum + 1)) ** self.alpha
        return min(self.maximum, int(self.minimum * (1 - rng.random() * mass) ** (-1 / self.alpha)))


@dataclass(frozen=True)
class Tenant:
    name: str
    share: float = 1
    priority: int = 0
    weight: float = 1
    reserved: int = 0
    max_active: int | None = None
    max_queue: int | None = None
    timeout_ms: float | None = None
    min_success: float | None = None
    rate_qps: float | None = None
    burst: int = 1
    prompt: Length | int | None = None
    output: Length | int | None = None
    prefix_group: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or type(self.priority) is not int:
            raise ValueError("invalid tenant")
        positive(share=self.share, weight=self.weight)
        if self.prefix_group is not None and (
            not isinstance(self.prefix_group, str) or not self.prefix_group.strip()
        ):
            raise ValueError("invalid tenant prefix group")
        dimensions(burst=self.burst)
        if self.min_success is not None:
            bounded(self.min_success, 1)
        if type(self.reserved) is not int or self.reserved < 0:
            raise ValueError("invalid reservation")
        for v in (self.max_active, self.max_queue):
            if v is not None:
                dimensions(limit=v)
        for v in (self.timeout_ms, self.rate_qps):
            if v is not None:
                positive(limit=v)
        for k in ("prompt", "output"):
            obj = getattr(self, k)
            if isinstance(obj, dict):
                object.__setattr__(self, k, Length(**obj))
            elif obj is not None and not isinstance(obj, Length):
                dimensions(tokens=obj)


@dataclass(frozen=True)
class PDScaling:
    min_p: int = 1
    min_d: int = 1
    target_p: int | None = None
    target_d: int | None = None
    warm_blocks: int = 0
    migrate: bool = True

    def __post_init__(self):
        dimensions(min_p=self.min_p, min_d=self.min_d)
        for value in (self.target_p, self.target_d):
            if value is not None:
                dimensions(target=value)
        if type(self.warm_blocks) is not int or self.warm_blocks < 0 or type(self.migrate) is not bool:
            raise ValueError("invalid cache transfer policy")


@dataclass(frozen=True)
class RolePool:
    """One letter per physical group of DP workers."""

    initial: str = "H-"
    mode: str = "auto"
    min_active: int = 1
    split_at: int = 2
    switch_ms: float = 10
    reuse_fraction: float = 1
    forecast_ms: float = 0
    utilization: float = 0.8
    warm_blocks: int = 0
    migrate: bool = True
    mpc: MPCConfig | None = None

    def __post_init__(self):
        if isinstance(self.mpc, dict):
            object.__setattr__(self, "mpc", MPCConfig(**self.mpc))
        if self.mpc is not None and (
            not isinstance(self.mpc, MPCConfig) or self.mode == "static" or self.forecast_ms
        ):
            raise ValueError("mpc requires a dynamic mode and replaces forecast_ms")
        dimensions(min_active=self.min_active, split_at=self.split_at)
        PDScaling(warm_blocks=self.warm_blocks, migrate=self.migrate)
        if not isinstance(self.initial, str) or set(self.initial) - set("PDH-"):
            raise ValueError("invalid physical group roles")
        if "H" not in self.initial and not {"P", "D"} <= set(self.initial):
            raise ValueError("initial roles need H or a P/D pair")
        if self.mode not in ("static", "auto", "split", "hybrid"):
            raise ValueError("invalid role mode")
        if self.min_active > len(self.initial.strip().replace("-", "")) or (
            self.mode == "split" and len(self.initial) < 2
        ):
            raise ValueError("insufficient groups")
        if not 0 <= self.reuse_fraction <= 1 or not 0 < self.utilization <= 1:
            raise ValueError("invalid reuse or utilization")
        if any(not isfinite(x) or x < 0 for x in (self.switch_ms, self.forecast_ms)):
            raise ValueError("invalid role timing")


@dataclass(frozen=True)
class TrafficConfig:
    qps: float
    duration_ms: float = 10000
    warmup_ms: float = 1000
    seeds: tuple[int, ...] = (0,)
    arrivals: str = "poisson"
    burst_period_ms: float = 1000
    burst_fraction: float = 0.2
    burst_multiplier: float = 5
    tenants: tuple[Tenant, ...] = (Tenant("default"),)
    policy: str = "fair"
    max_queue: int = 128
    timeout_ms: float = 1000
    shed_at: int | None = None
    protect_priority: int = 1
    min_replicas: int = 1
    max_replicas: int = 1
    scale_interval_ms: float = 100
    target_slots: int | None = None
    idle_ms: float = 1000
    startup_ms: float = 500
    storage_gbs: float = 32
    host_gbs: float = 64
    gpu_hourly: float = 0
    min_success: float = 0.99
    max_drift: float = 0.05
    max_loss: float = 0.0
    min_samples: int = 10
    trace: bool = False
    pd_scaling: PDScaling | None = None
    role_pool: RolePool | None = None
    slo_scope: str = "pooled"

    def __post_init__(self):
        if self.slo_scope not in ("pooled", "per_seed"):
            raise ValueError("slo_scope requires pooled or per_seed")
        if isinstance(self.role_pool, dict):
            object.__setattr__(self, "role_pool", RolePool(**self.role_pool))
        if self.role_pool is not None and (
            not isinstance(self.role_pool, RolePool) or self.pd_scaling is not None
        ):
            raise ValueError("role_pool requires RolePool and replaces pd_scaling")
        if isinstance(self.pd_scaling, dict):
            object.__setattr__(self, "pd_scaling", PDScaling(**self.pd_scaling))
        if self.pd_scaling is not None and not isinstance(self.pd_scaling, PDScaling):
            raise TypeError("invalid PD scaling parameters")
        positive(
            qps=self.qps,
            duration=self.duration_ms,
            period=self.burst_period_ms,
            timeout=self.timeout_ms,
            interval=self.scale_interval_ms,
            storage=self.storage_gbs,
            host=self.host_gbs,
        )
        dimensions(max_queue=self.max_queue, max_replicas=self.max_replicas, min_samples=self.min_samples)
        for v in (self.warmup_ms, self.idle_ms, self.startup_ms, self.gpu_hourly):
            bounded(v)
        for v in (self.min_success, self.max_drift, self.max_loss):
            bounded(v, 1)
        if (
            not 0 < self.burst_fraction < 1
            or not isfinite(self.burst_multiplier)
            or self.burst_multiplier < 1
        ):
            raise ValueError("invalid burst parameters")
        if not isfinite(self.horizon):
            raise ValueError("invalid observation horizon")
        if self.arrivals not in ("poisson", "burst", "regular") or self.policy not in (
            "priority",
            "fair",
            "fcfs",
        ):
            raise ValueError("invalid arrival process or policy")
        if type(self.min_replicas) is not int or not 0 <= self.min_replicas <= self.max_replicas:
            raise ValueError("invalid replica limits")
        if self.target_slots is not None:
            dimensions(target_slots=self.target_slots)
        if self.shed_at is not None:
            dimensions(shed_at=self.shed_at)
            if self.shed_at > self.max_queue:
                raise ValueError("overload threshold exceeds queue capacity")
        if type(self.protect_priority) is not int or type(self.trace) is not bool:
            raise ValueError("invalid priority or trace")
        if (
            not self.seeds
            or any(type(s) is not int for s in self.seeds)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("expected distinct seeds")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        tenants = tuple(Tenant(**t) if isinstance(t, dict) else t for t in self.tenants)
        if (
            not tenants
            or any(not isinstance(t, Tenant) for t in tenants)
            or len({t.name for t in tenants}) != len(tenants)
        ):
            raise ValueError("expected distinct tenants")
        object.__setattr__(self, "tenants", tenants)

    @property
    def horizon(self):
        return self.duration_ms + self.warmup_ms

    def generate(self, seed, prompt, output):
        clock = Random(seed)
        mix = Random(repr((seed, "tenants")))
        lengths = Random(repr((seed, "lengths")))

        def draw(v):
            return v.sample(lengths) if isinstance(v, Length) else v

        period = self.burst_period_ms
        high = self.burst_fraction
        norm = 1 + high * (self.burst_multiplier - 1)
        split = high * self.burst_multiplier / norm
        # Transform the same homogeneous Poisson clock for paired burst experiments.
        index = 0
        tick = 0.0 if self.arrivals == "regular" else clock.expovariate(self.qps / 1000)
        while True:
            at = tick
            if self.arrivals == "burst":
                cycles, offset = divmod(tick, period)
                u = offset / period
                phase = u * norm / self.burst_multiplier if u < split else high + (u - split) * norm
                at = (cycles + phase) * period
            if at >= self.horizon:
                break
            tenant = mix.choices(self.tenants, [x.share for x in self.tenants])[0]
            yield (
                tenant,
                Request(str(index), draw(tenant.prompt or prompt), draw(tenant.output or output), at),
            )
            index += 1
            tick = (
                index * 1000 / self.qps
                if self.arrivals == "regular"
                else tick + clock.expovariate(self.qps / 1000)
            )


@dataclass
class Worker:
    id: int
    ready_at: float
    remaining: float = 0
    idle_since: float = 0
    live: list = field(default_factory=list)
    finish: float = inf
    lanes: list = field(default_factory=list)


@dataclass
class TrafficResult:
    plan: Plan
    traffic: TrafficConfig
    cards: int
    fits: bool
    metrics: dict
    requests: list
    timeline: list


class Replay:
    def __init__(self, cfg, plan, unit, weights, shard, options, seed):
        self.cfg, self.plan, self.unit = cfg, plan, unit
        self.weights, self.shard = weights, shard
        self.seed = seed
        self.now = 0.0
        self.reports, self.timeline = [], []
        self.workers = []
        self.serial = 0
        self.next_scale = 0.0
        self.queues = {t.name: deque() for t in cfg.tenants}
        self.users = {t.name: t for t in cfg.tenants}
        self.owners = {}
        self.active = Counter()
        self.credits = {t.name: t.burst for t in cfg.tenants}
        self.refill = Counter()
        self.finish_tag = Counter()
        self.virtual = 0.0
        self.chunk = options["prefill_chunk_size"] or unit.model_context
        self.budget = options["max_num_batched_tokens"] or unit.model_context * plan.batch
        self.span = options["block"] * plan.kv_ranks
        self.ttft = options["target_ttft_ms"] or inf
        self.gap = options["target_tpot_ms"] or inf
        self.window = unit.cache_window
        self.fine_event = options.get("_fine_event_overhead") or fine_event_overhead.get() or {}
        self.busy_card_ms=self.loading_card_ms=0.
        self.rounds = self.loaded = self.card_ms = self.busy = self.peak_queue = self.peak_workers = 0
        self.queue_area = [0.0, 0.0]
        self.backlog = [0, 0]
        self.qmax = 0
        self.emitted = self.prefilled = 0
        self.scale_counts = Counter()
        for _ in range(cfg.min_replicas):
            self.start(warm=True)

    def event(self, kind, **data):
        if self.cfg.trace:
            self.timeline.append(dict(kind=kind, at_ms=self.now, seed=self.seed, **data))

    def start(self, warm=False):
        self.serial += 1
        w = Worker(self.serial, self.now + (0 if warm else self.cfg.startup_ms), 0 if warm else self.weights)
        self.workers.append(w)
        self.peak_workers = max(self.peak_workers, len(self.workers))
        if not warm:
            self.scale_counts["starts"] += 1
        self.event("warm" if warm else "start", worker=w.id, load_start_ms=w.ready_at)

    def scale(self):
        c = self.cfg
        demand = sum(self.active.values()) + sum(map(len, self.queues.values()))
        target = min(c.max_replicas, max(c.min_replicas, ceil(demand / (c.target_slots or self.plan.batch))))
        for _ in range(target - len(self.workers)):
            self.start()
        for w in reversed(self.workers[:]):
            if len(self.workers) <= target:
                break
            if not w.live and not w.remaining and self.now - w.idle_since + EPS >= c.idle_ms:
                self.workers.remove(w)
                self.scale_counts["stops"] += 1
                self.event("stop", worker=w.id)
        self.next_scale = self.now + c.scale_interval_ms

    def report(self, r, status, **extra):
        self.reports.append(
            dict(
                id=r.id,
                tenant=self.owners[r.id],
                seed=self.seed,
                status=status,
                arrival_ms=r.arrival_ms,
                prompt=r.prompt,
                output=r.output,
                end_ms=self.now,
                **extra,
            )
        )

    def enqueue(self, t, r):
        c = self.cfg
        name = t.name
        self.owners[r.id] = name
        if t.rate_qps:
            credit = min(t.burst, self.credits[name] + (self.now - self.refill[name]) * t.rate_qps / 1000)
            self.refill[name] = self.now
            self.credits[name] = credit
            if credit + EPS < 1:
                return self.report(r, "limited")
            self.credits[name] -= 1
        n = sum(map(len, self.queues.values()))
        if c.shed_at and n >= c.shed_at and t.priority < c.protect_priority:
            return self.report(r, "shed")
        q = self.queues[name]
        if n >= c.max_queue or (t.max_queue and len(q) >= t.max_queue):
            return self.report(r, "rejected")
        # Weighted virtual finish tags include the generated token budget.
        tag = max(self.virtual, self.finish_tag[name]) + (r.prompt + r.output) / t.weight
        self.finish_tag[name] = tag
        q.append((r, tag, self.now + (t.timeout_ms or c.timeout_ms)))
        self.peak_queue = max(self.peak_queue, n + 1)

    def choose(self, w):
        local = Counter(self.owners[j.request.id] for j in w.live)
        free = self.plan.batch - len(w.live)
        choices = []
        for name, q in self.queues.items():
            if not q:
                continue
            t = self.users[name]
            if t.max_active and self.active[name] >= t.max_active:
                continue
            held = sum(max(0, u.reserved - local[u.name]) for u in self.cfg.tenants if u.name != name)
            if free <= held:
                continue
            r, tag, _ = q[0]
            order = {"priority": -t.priority, "fair": tag, "fcfs": r.arrival_ms}[self.cfg.policy]
            choices.append((order, r.arrival_ms, int(r.id), name))
        if not choices:
            return False
        name = min(choices)[-1]
        r, tag, _ = self.queues[name].popleft()
        self.virtual = max(self.virtual, tag)
        self.active[name] += 1
        w.live.append(Job(r, w.id, first_start=self.now))
        return True

    def launch(self, w):
        remaining = self.budget
        lanes = []
        # A token is guaranteed to each resident request, decode included.
        for i, j in enumerate(w.live):
            lane = j.lane(min(self.chunk, remaining // (len(w.live) - i)))
            remaining -= lane.query
            lanes.append(lane)
        pages = sum(
            ceil(min(self.window, j.request.prompt + j.request.output - 1) / self.span) for j in w.live
        )
        cost = self.unit.price(w.id, [(lanes, pages, 0)])
        fine_overhead = 0.0
        prefill_ms = float(self.fine_event.get("prefill_ms", 0.0) or 0.0)
        decode_ms = float(self.fine_event.get("decode_ms", 0.0) or 0.0)
        for j, lane in zip(w.live, lanes):
            if lane.decode:
                fine_overhead += decode_ms * lane.query
            elif j.request.prompt:
                fine_overhead += prefill_ms * lane.query / j.request.prompt
        w.finish = self.now + cost["ms"] + fine_overhead
        w.lanes = lanes
        self.rounds += 1
        self.event(
            "round",
            worker=w.id,
            end_ms=w.finish,
            ids=[l.id for l in lanes],
            queries=[l.query for l in lanes],
            decode=[l.decode for l in lanes],
            fine_overhead_ms=fine_overhead,
        )

    def complete(self, w):
        keep = []
        for j, lane in zip(w.live, w.lanes):
            if not lane.decode and self.cfg.warmup_ms <= self.now < self.cfg.horizon:
                self.prefilled += lane.query
            j.context += lane.query
            j.high = j.context
            if lane.emit:
                j.times.append(self.now)
                if self.cfg.warmup_ms <= self.now < self.cfg.horizon:
                    self.emitted += 1
            r = j.request
            if len(j.times) < r.output:
                keep.append(j)
                continue
            self.active[self.owners[r.id]] -= 1
            first = j.times[0] - r.arrival_ms
            gap = max((b - a for a, b in zip(j.times, j.times[1:])), default=0.0)
            self.report(
                r,
                "completed",
                worker=w.id,
                queue_ms=j.first_start - r.arrival_ms,
                ttft_ms=first,
                token_ms=j.times, max_gap_ms=gap,
                latency_ms=self.now - r.arrival_ms,
                met=first <= self.ttft + EPS and gap <= self.gap + EPS,
            )
        w.live = keep
        w.finish = inf
        if not keep:
            w.idle_since = self.now

    def run(self, stream):
        c = self.cfg
        incoming = iter(stream)
        item = next(incoming, None)

        def next_at():
            return item[1].arrival_ms if item else inf

        mid = c.warmup_ms + c.duration_ms / 2
        boundaries = deque([c.warmup_ms, mid, c.horizon])
        while True:
            # Count outstanding work immediately before events at each boundary.
            if boundaries and self.now >= boundaries[0]:
                point = boundaries.popleft()
                if point != mid:
                    self.backlog[int(point == c.horizon)] = sum(map(len, self.queues.values())) + sum(
                        self.active.values()
                    )
            for w in self.workers:
                if w.finish <= self.now + EPS:
                    self.complete(w)
            for q in self.queues.values():
                while q and q[0][2] <= self.now + EPS:
                    r = q.popleft()[0]
                    self.report(r, "timeout", queue_ms=self.now - r.arrival_ms)
            while item and next_at() <= self.now:
                self.enqueue(*item)
                item = next(incoming, None)
            if self.now >= c.horizon and not any(self.queues.values()) and not any(self.active.values()):
                break
            if self.next_scale <= self.now:
                self.scale()
            available = [w for w in self.workers if w.finish == inf and not w.remaining]
            while available:
                w = min(available, key=lambda x: (len(x.live), x.id))
                if len(w.live) == self.plan.batch or not self.choose(w):
                    available.remove(w)
            for w in self.workers:
                if w.live and w.finish == inf:
                    self.launch(w)
            waiting = sum(map(len, self.queues.values()))
            loading = [w for w in self.workers if w.remaining and w.ready_at <= self.now]
            rate = min(c.storage_gbs / max(1, len(loading)), c.host_gbs, self.shard) * 1e6
            end = min(
                next_at(),
                self.next_scale,
                boundaries[0] if boundaries else inf,
                min((q[0][2] for q in self.queues.values() if q), default=inf),
                min((w.finish for w in self.workers), default=inf),
                min((w.ready_at for w in self.workers if w.ready_at > self.now), default=inf),
                min((self.now + w.remaining / rate for w in loading), default=inf),
            )
            dt = end - self.now
            if dt < 0 or not isfinite(dt):
                raise RuntimeError("invalid traffic event time")
            self.card_ms += dt * len(self.workers) * self.plan.cards
            self.busy_card_ms+=dt*sum(w.finish<inf for w in self.workers)*self.plan.cards
            self.loading_card_ms+=dt*sum(w.finish==inf and w.ready_at>self.now or w.remaining>0 for w in self.workers)*self.plan.cards
            if c.warmup_ms <= self.now < c.horizon:
                self.queue_area[int(self.now >= mid)] += waiting * dt
                self.qmax = max(self.qmax, waiting)
                self.busy += dt * sum(w.finish < inf for w in self.workers)
            for w in loading:
                moved = min(w.remaining, dt * rate)
                self.loaded += moved
                w.remaining -= moved
                if w.remaining <= rate * EPS:
                    self.loaded += w.remaining
                    w.remaining = 0
                    w.idle_since = end
                    if c.trace:
                        self.timeline.append(
                            {"kind": "ready", "worker": w.id, "at_ms": end, "seed": self.seed}
                        )
            self.now = end
        return self.summary()

    def summary(self):
        c = self.cfg
        cohort = [x for x in self.reports if c.warmup_ms <= x["arrival_ms"] < c.horizon]
        done = [
            x for x in self.reports if x["status"] == "completed" and c.warmup_ms <= x["end_ms"] < c.horizon
        ]
        seconds = c.duration_ms / 1000
        counts = Counter(x["status"] for x in cohort)
        good = sum(x.get("met", False) for x in cohort)
        completed = counts["completed"]
        change = self.backlog[1] - self.backlog[0]
        drift = change / max(len(cohort), 1)
        ratio = good / max(len(cohort), 1)
        loss = (len(cohort) - completed) / max(1, len(cohort))
        halves = [v * 2 / c.duration_ms for v in self.queue_area]
        trend = 2 * (halves[1] - halves[0]) / max(1, len(cohort))
        violations = []
        if len(cohort) < c.min_samples or not done:
            violations.append("insufficient_window")
        if drift > c.max_drift or trend > c.max_drift:
            violations.append("backlog_growth")
        if loss > c.max_loss:
            violations.append("loss")
        if ratio < c.min_success or not good:
            violations.append("slo")
        for t in c.tenants:
            if t.min_success:
                rows = [x for x in cohort if x["tenant"] == t.name]
                if not rows or sum(x.get("met", False) for x in rows) / len(rows) < t.min_success:
                    violations.append("tenant:" + t.name)
        return {
            "seed": self.seed,
            "latency_ms": distribution(x["latency_ms"] for x in cohort if x["status"] == "completed"),
            "arrivals": len(cohort),
            "offered_qps": len(cohort) / seconds,
            "counts": dict(counts),
            "completed_in_window": len(done),
            "completed_qps": len(done) / seconds,
            "good_qps": sum(x["met"] for x in done) / seconds,
            "output_tps": self.emitted / seconds,
            "mean_queue": sum(self.queue_area) / c.duration_ms,
            "peak_queue": self.qmax,
            "half_queue_means": halves,
            "queue_trend": trend,
            "input_tps": self.prefilled / seconds,
            "backlog": self.backlog,
            "backlog_slope_qps": change / seconds,
            "drift": drift,
            "success_rate": ratio,
            "good": good,
            "losses": len(cohort) - completed,
            "sustainable": not violations,
            "violations": violations,
            "loss_rate": loss,
            "peak_replicas": self.peak_workers,
            "starts": self.scale_counts["starts"],
            "stops": self.scale_counts["stops"],
            "loaded_bytes": self.loaded,
            "max_queue_before_dispatch": self.peak_queue,
            "busy_instances": self.busy / c.duration_ms,
            "card_ms": self.card_ms,
            **(dict(busy_card_ms=self.busy_card_ms, loading_card_ms=self.loading_card_ms) if hasattr(self,"busy_card_ms") else {}),
            "cost": self.card_ms * c.gpu_hourly / 3600000,
            "rounds": self.rounds,
            "end_ms": self.now,
            "drain_ms": self.now - c.horizon,
        }


def simulate(traffic, model, plan, device, topology, prompt, output, **options):
    from ifsim.planner import predict

    if options.get("pd") is not None:
        from ifsim.serving.elastic import simulate_pd

        return simulate_pd(traffic, model, plan, device, topology, prompt, output, **options)
    cfg = TrafficConfig(**traffic) if isinstance(traffic, dict) else traffic
    if not isinstance(cfg, TrafficConfig):
        raise TypeError("expected TrafficConfig")
    if cfg.role_pool is not None:
        raise ValueError("role_pool requires pd")
    if cfg.pd_scaling is not None:
        raise ValueError("pd_scaling requires pd")
    if plan.dp != 1 or plan.ep != 1 or options["cp_algorithm"] == "auto":
        raise ValueError("traffic uses independent replicas with DP=EP=1 and a fixed CP layout")
    if sum(t.reserved for t in cfg.tenants) > plan.batch or (cfg.target_slots or 1) > plan.batch:
        raise Incompatible("reservation or scale target exceeds local batch")
    if sum(t.reserved for t in cfg.tenants) == plan.batch and any(not t.reserved for t in cfg.tenants):
        raise Incompatible("no unreserved tenant slots")
    for key, default in {
        "agent": None,
        "pd": None,
        "prefix_cache": None,
        "requests": None,
        "serving": None,
        "closed_loop": False,
        "scheduling_policy": "fcfs",
        "preemption": "recompute",
        "max_cache_pages": None,
        "ep_policy": "least_loaded",
        "kernel_details": False,
        "kv_source": None,
    }.items():
        if options.pop(key, default) != default:
            raise ValueError("traffic cannot combine with " + key)
    for v in ("prefill_chunk_size", "max_num_batched_tokens"):
        if options[v] is not None:
            dimensions(tokens=options[v])
    if options["max_num_batched_tokens"] is not None and options["max_num_batched_tokens"] < plan.batch:
        raise Incompatible("batch exceeds round token budget")
    for v in ("target_ttft_ms", "target_tpot_ms"):
        if options[v] is not None:
            positive(target=options[v])
    dimensions(prompt=prompt, output=output)
    for t in cfg.tenants:
        p = t.prompt or prompt
        o = t.output or output
        n = (p.maximum if isinstance(p, Length) else p) + (o.maximum if isinstance(o, Length) else o)
        if n > model.context:
            raise Incompatible("length distribution exceeds model context")
    if options.get("moe") is not None:
        from ifsim.operators.moe import MoEConfig

        moe = options["moe"]
        if isinstance(moe, dict):
            moe = MoEConfig(**moe)
        # Probe static resident weights with time-varying routing disabled.
        options["moe"] = moe
    static = {
        k: v
        for k, v in options.items()
        if k not in ("target_ttft_ms", "target_tpot_ms", "prefill_chunk_size", "max_num_batched_tokens")
    }
    if static.get("moe"):
        static["moe"] = replace(static["moe"], hot_stride=0, hot_schedule=())
    probe = predict(
        model, replace(plan, batch=1), device=device, topology=topology, prompt=1, output=1, **static
    )
    if not probe.fits:
        raise Incompatible("weights exceed HBM")
    weights = sum(s.weights for s in probe.stages) * plan.cards / plan.pp
    # Parallel device writes finish at the slowest stage.
    shard = device.bandwidth * weights / max(s.weights for s in probe.stages)
    reports, timeline, runs = [], [], []
    peak = probe.peak.total
    for seed in cfg.seeds:
        unit = Compute(model, plan, dict(options), device, topology, False)
        unit.model_context = model.context
        unit.cache_window = options.get("sliding_window") or model.window or model.context
        replay = Replay(cfg, plan, unit, weights, shard, options, seed)
        runs.append(replay.run(cfg.generate(seed, prompt, output)))
        good = sum(x.get("met", False) for x in replay.reports)
        runs[-1]["cost_per_good_request"] = runs[-1]["cost"] / good if good else None
        reports.extend(replay.reports)
        timeline.extend(replay.timeline)
        peak = max(peak, unit.peak)
    return aggregate(plan,cfg,runs,weights,peak,reports,timeline)


def aggregate(plan,cfg,runs,weights,peak,reports,timeline):
    cohort = [x for x in reports if cfg.warmup_ms <= x["arrival_ms"] < cfg.horizon]

    def summarize(rows):
        return dict(
            arrivals=len(rows),
            counts=dict(Counter(x["status"] for x in rows)),
            success_rate=sum(x.get("met", False) for x in rows) / max(1, len(rows)),
            **{
                k: distribution(x.get(k) for x in rows)
                for k in ("latency_ms", "ttft_ms", "queue_ms", "max_gap_ms")
            },
        )

    m = summarize(cohort)
    m["tenants"] = {}
    seconds = cfg.duration_ms * len(runs) / 1000
    for t in cfg.tenants:
        stats = summarize([x for x in cohort if x["tenant"] == t.name])
        completions = [
            x
            for x in reports
            if x["tenant"] == t.name
            and x["status"] == "completed"
            and cfg.warmup_ms <= x["end_ms"] < cfg.horizon
        ]
        stats.update(
            completed_qps=len(completions) / seconds, good_qps=sum(x["met"] for x in completions) / seconds
        )
        m["tenants"][t.name] = stats
    for key in (
        "offered_qps",
        "completed_qps",
        "good_qps",
        "input_tps",
        "output_tps",
        "mean_queue",
        "busy_instances",
    ):
        m[key] = sum(x[key] for x in runs) / len(runs)
    m.update(
        runs=runs,
        sustainable=all(x["sustainable"] for x in runs),
        weights_bytes=weights,
        peak_bytes=peak,
        peak_replicas=max(x["peak_replicas"] for x in runs),
        cost=sum(x["cost"] for x in runs),
        total_requests=len(reports),
    )
    good = sum(x.get("met", False) for x in reports)
    m["cost_per_good_request"] = m["cost"] / good if good else None
    return TrafficResult(plan, cfg, cfg.max_replicas * plan.cards, True, m, reports, timeline)


def search_limits(opts, cfg):
    """Consume shared open-traffic constraints before passing options to predict."""
    if "max_cost_per_task" in opts:
        if "max_cost_per_request" in opts:
            raise ValueError("provide a single task cost bound")
        opts["max_cost_per_request"] = opts.pop("max_cost_per_task")
    if "min_task_success" in opts:
        minimum = opts.pop("min_task_success")
        bounded(minimum, 1)
        cfg = replace(cfg, min_success=max(cfg.min_success, minimum))
    if "task_tail_bound" in opts or "task_concurrencies" in opts:
        raise ValueError("use open arrival rates and empirical tail constraints")
    limits = {
        k: opts.pop(k, None)
        for k in (
            "max_cost_per_request",
            "min_task_goodput",
            "max_task_ms",
            "max_task_p95_ms",
            "max_task_p99_ms",
        )
    }
    for k, v in limits.items():
        if v is not None:
            if k == "min_task_goodput":
                bounded(v)
            else:
                positive(limit=v)
    return cfg, limits


def meets_limits(m, cfg, limits, min_hit=0):
    """Keep the public pooled metrics intact, including for worst-seed ranking."""
    if not m["sustainable"]:
        return False
    rows = m["runs"] if cfg.slo_scope == "per_seed" else [m]
    for row in rows:
        if row["good_qps"] < (limits["min_task_goodput"] or 0) or row.get("hit_rate", 0) < min_hit:
            return False
        if limits["max_cost_per_request"] and row["cost_per_good_request"] > limits["max_cost_per_request"]:
            return False
        for k, bound in (("max", "max_task_ms"), ("p95", "max_task_p95_ms"), ("p99", "max_task_p99_ms")):
            if limits[bound] and row["latency_ms"][k] > limits[bound]:
                return False
    m["search_metrics"] = {
        "slo_scope": cfg.slo_scope,
        "good_qps": min(x["good_qps"] for x in rows),
        "output_tps": min(x["output_tps"] for x in rows),
        "cost_per_good_request": max(x["cost_per_good_request"] for x in rows),
        "latency_ms": {k: max(x["latency_ms"][k] for x in rows) for k in ("max", "p95", "p99")},
    }
    return True


def search_traffic(
    model,
    cards,
    batches,
    kwargs,
    objective,
    max_ttft_ms,
    max_tpot_ms,
    tp_sizes,
    pp_sizes,
    cp_sizes,
    pcp_sizes,
    dcp_sizes,
    chunk_sizes,
    pareto=False,
    pareto_metrics=None,
    **other,
):
    from ifsim.planner import predict

    if other.get("pd") is not None:
        from ifsim.serving.elastic import search_open

        return search_open(
            model,
            cards,
            batches,
            kwargs,
            objective,
            max_ttft_ms,
            max_tpot_ms,
            tp_sizes,
            pp_sizes,
            cp_sizes,
            pcp_sizes,
            dcp_sizes,
            chunk_sizes,
            **other,
        )
    if objective not in ("throughput", "sustainable_qps", "goodput", "latency", "cost", "pareto"):
        raise ValueError("invalid traffic search objective")
    if any(x is not None for x in other.values()):
        raise ValueError(
            "unsupported search axes: " + ", ".join(k for k, v in other.items() if v is not None)
        )
    opts = dict(kwargs)
    cfg = opts.pop("traffic")
    if isinstance(cfg, dict):
        cfg = TrafficConfig(**cfg)
    if not isinstance(cfg, TrafficConfig):
        raise TypeError("expected traffic config")
    rates = opts.pop("qps_values", None)
    replicas = opts.pop("replica_limits", None)
    cfg, limits = search_limits(opts, cfg)
    price = limits["max_cost_per_request"]
    if (price or objective in ("cost", "pareto") or pareto) and not cfg.gpu_hourly:
        raise ValueError("cost search requires gpu_hourly")
    for key, value in (("target_ttft_ms", max_ttft_ms), ("target_tpot_ms", max_tpot_ms)):
        if value is not None:
            opts[key] = min(value, opts.get(key) or inf)
    if chunk_sizes is not None and opts.get("prefill_chunk_size") is not None:
        raise ValueError("choose a fixed chunk or sweep")
    axes = []
    for values, base in [
        (tp_sizes, 1),
        (pp_sizes, 1),
        (cp_sizes, 1),
        (pcp_sizes, 1),
        (dcp_sizes, 1),
        (batches, 1),
        (chunk_sizes, opts.get("prefill_chunk_size")),
        (rates, cfg.qps),
        (replicas, cfg.max_replicas),
    ]:
        if values is not None and not values:
            raise ValueError("empty traffic sweep")
        axes.append(list(dict.fromkeys(values or [base])))
    rows = []
    for tp, pp, cp, pcp, dcp, batch, chunk, rate, limit in product(*axes):
        plan = Plan(tp=tp, pp=pp, batch=batch, cp=cp, pcp=pcp, dcp=dcp)
        variant = replace(cfg, qps=rate, max_replicas=limit)
        if plan.cards * limit > cards:
            continue
        try:
            row = predict(model, plan, traffic=variant, **dict(opts, prefill_chunk_size=chunk))
        except Incompatible:
            continue
        if row.cards>cards:
            continue
        m = row.metrics
        m["prefill_chunk_size"] = chunk
        if meets_limits(m, cfg, limits):
            pricing = getattr(row, "pricing", None)
            if pricing and pricing.get("fine_search", {}).get("enabled"):
                fine = pricing["fine_search"]
                scope = m["search_metrics"]
                fine.update(
                    good_qps=scope["good_qps"],
                    output_tps=scope["output_tps"],
                    cost=scope["cost_per_good_request"],
                    cost_per_good_request=scope["cost_per_good_request"],
                    latency_p99_ms=scope["latency_ms"]["p99"],
                )
                if objective == "cost":
                    fine["score"] = -float(scope["cost_per_good_request"])
            rows.append(row)

    def key(r):
        m = r.metrics["search_metrics"]
        primary = {
            "sustainable_qps": -r.traffic.qps,
            "throughput": -m["output_tps"],
            "goodput": -m["good_qps"],
            "latency": m["latency_ms"]["p95"],
            "cost": m["cost_per_good_request"],
            "pareto": (-m["good_qps"], m["cost_per_good_request"], m["latency_ms"]["p99"]),
        }
        return primary[objective], -m["good_qps"], r.metrics["cost"], r.cards

    ordered = sorted(rows, key=key)
    use_pareto = pareto or objective == "pareto"
    if not use_pareto:
        return ordered
    allowed = {
        "good_qps",
        "output_tps",
        "input_tps",
        "latency_p99_ms",
        "latency_p95_ms",
        "cost_per_good_request",
        "cost",
        "ttft_ms",
        "tpot_ms",
    }
    metrics = tuple(pareto_metrics or ("good_qps", "latency_p99_ms", "cost_per_good_request"))
    if not metrics or any(not isinstance(x, str) or x not in allowed for x in metrics):
        raise ValueError("pareto_metrics must contain supported metric names")

    def value(row, metric):
        m = row.metrics["search_metrics"]
        fine = getattr(row, "pricing", {}) or {}
        fine = fine.get("fine_search", {}) or {}
        if metric == "good_qps":
            return m["good_qps"]
        if metric == "output_tps":
            return m["output_tps"]
        if metric == "input_tps":
            return m.get("input_tps", 0.0)
        if metric in ("latency_p99_ms", "latency_p95_ms"):
            return m["latency_ms"][metric.rsplit("_", 2)[1]]
        if metric in ("cost_per_good_request", "cost"):
            return m["cost_per_good_request"]
        if metric in ("ttft_ms", "tpot_ms"):
            return fine.get(metric, float("inf"))
        raise AssertionError(metric)

    maximize = {"good_qps", "output_tps", "input_tps"}

    def dominates(left, right):
        left_values = [value(left, metric) for metric in metrics]
        right_values = [value(right, metric) for metric in metrics]
        better_or_equal = all(
            a >= b if metric in maximize else a <= b
            for metric, a, b in zip(metrics, left_values, right_values)
        )
        strictly_better = any(
            a > b if metric in maximize else a < b
            for metric, a, b in zip(metrics, left_values, right_values)
        )
        return better_or_equal and strictly_better

    frontier = [
        row
        for row in ordered
        if not any(dominates(other, row) for other in ordered if other is not row)
    ]
    candidate_count = len(ordered)
    event_enabled = any(
        bool((getattr(row, "pricing", {}) or {}).get("fine_event_replay", {}).get("enabled"))
        for row in ordered
    )
    cost_rows = [
        {
            "rank": rank,
            "plan": repr(row.plan),
            "qps": row.traffic.qps,
            "cost_per_good_request": row.metrics["search_metrics"]["cost_per_good_request"],
            "good_qps": row.metrics["search_metrics"]["good_qps"],
            "latency_p99_ms": row.metrics["search_metrics"]["latency_ms"]["p99"],
        }
        for rank, row in enumerate(ordered, 1)
    ]
    frontier_ids = {id(row) for row in frontier}
    for rank, row in enumerate(ordered, 1):
        metrics_row = row.metrics["search_metrics"]
        metrics_row["pareto"] = id(row) in frontier_ids
        metrics_row["pareto_metrics"] = metrics
        pricing = getattr(row, "pricing", None)
        if pricing is not None:
            fine = pricing.setdefault("fine_search", {})
            fine["pareto"] = id(row) in frontier_ids
            fine["pareto_metrics"] = metrics
            fine["dynamic_cost"] = {
                "enabled": True,
                "event_replay": bool(
                    pricing.get("fine_event_replay", {}).get("enabled")
                ),
                "candidate_count": candidate_count,
                "rank": rank,
                "cost_per_good_request": metrics_row["cost_per_good_request"],
                "good_qps": metrics_row["good_qps"],
                "latency_p99_ms": metrics_row["latency_ms"]["p99"],
                "pareto": id(row) in frontier_ids,
                "source": "event_replay_candidate_search"
                if event_enabled
                else "theoretical_candidate_search",
                "candidates": cost_rows,
            }
            pricing["fine_multi_search"] = {
                "enabled": True,
                "objective": objective,
                "event_replay": bool(
                    pricing.get("fine_event_replay", {}).get("enabled")
                ),
                "candidate_count": candidate_count,
                "pareto_count": len(frontier),
                "pareto_metrics": metrics,
                "rank": rank,
                "pareto": id(row) in frontier_ids,
                "cost_candidates": cost_rows,
                "source": "event_replay_multi_candidate_search"
                if event_enabled
                else "theoretical_multi_candidate_search",
            }
            contract = pricing.get("evidence_contract")
            if isinstance(contract, dict):
                contract["fine_multi_search"] = pricing["fine_multi_search"]
    return [row for row in ordered if id(row) in frontier_ids]

# Stable legacy import paths for annotations and pickles.
Length.__module__ = "ifsim.traffic"
PDScaling.__module__ = "ifsim.traffic"
RolePool.__module__ = "ifsim.traffic"
Tenant.__module__ = "ifsim.traffic"
TrafficConfig.__module__ = "ifsim.traffic"
