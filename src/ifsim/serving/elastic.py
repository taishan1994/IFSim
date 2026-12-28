"""Open arrivals, DAG admission and independent PD pools on one event clock."""

from ifsim.model.inputs import bind_arrivals
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from itertools import product
from math import ceil, inf
from types import SimpleNamespace

from ifsim.distributed.plan import Plan
from ifsim.serving.continuous import Request, distribution
from ifsim.serving.joint_cache import unfinished
from ifsim.serving.pd import EPS, PDConfig, run_pd
from ifsim.serving.prefix_cache import Entry, PrefixCacheConfig
from ifsim.distributed.reshard import reshard_kv
from ifsim.serving.schedule import Incompatible
from ifsim.serving.stochastic import AgentConfig
from ifsim.serving.traffic import PDScaling, Replay, TrafficConfig, meets_limits, search_limits


from .snapshots import identity as namespace


def workload(cfg, seed, prompt, output, cache, requests, agent):
    arrivals = bind_arrivals(list(cfg.generate(seed, prompt, output)),seed)
    owners = {}
    info = {}
    trace = []
    if agent is not None or requests is not None:
        if not requests or cache.shared_tokens:
            raise ValueError("DAG traffic requires a template and explicit prefix IDs")
        if any(t.prompt or t.output for t in cfg.tenants):
            raise ValueError("DAG lengths come from the template")
        a = AgentConfig(**agent) if isinstance(agent, dict) else agent or AgentConfig()
        if not isinstance(a, AgentConfig):
            raise ValueError("invalid agent")
        template = [Request(**r) if isinstance(r, dict) else r for r in requests]
        if not arrivals:
            return trace, owners, info
        nodes, info, _ = replace(a, copies=len(arrivals), concurrency=1).compile(template, seed)
        for r in nodes:
            t, root = arrivals[int(r.id.split("/", 1)[0])]
            owners[r.id] = t.name
            from ifsim.planner.pricing import active
            audit=active.get()
            if audit and audit.get("assets"):
                audit.setdefault("asset_domains",{})[r.id]=namespace(t,r.cache_namespace)
            trace.append(
                replace(
                    r,
                    cache_namespace=namespace(t, r.cache_namespace),
                    arrival_ms=0 if r.parents else root.arrival_ms,
                )
            )
    else:
        for t, r in arrivals:
            owners[r.id] = t.name
            trace.append(replace(r, cache_namespace=namespace(t, r.cache_namespace)))
    return trace, owners, info


class Gateway:
    # Reuse the same ingress token bucket, tenant FIFO and loss accounting.
    enqueue = Replay.enqueue
    summary = Replay.summary

    def __init__(self, cfg, seed, owners):
        self.cfg, self.seed, self.owners = cfg, seed, owners
        self.users = {t.name: t for t in cfg.tenants}
        self.queues = {t.name: deque() for t in cfg.tenants}
        self.credits = {t.name: t.burst for t in cfg.tenants}
        self.refill = Counter()
        self.finish_tag = Counter()
        self.virtual = self.peak_queue = 0
        self.jobs = {}
        self.active = Counter()
        self.reports = []
        self.drops = set()
        self.skip = 0
        self.now = self.tick = 0.0
        self.card_ms = self.busy = self.peak_workers = self.qmax = self.loaded = 0
        self.emitted = self.prefilled = self.rounds = 0
        self.scale_counts = Counter()
        self.backlog = [0, 0]
        self.queue_area = [0.0, 0.0]
        self.cost = 0.0
        self.totals = Counter()
        self.moving = {}
        self.boot = {}
        self.retiring = set()
        self.cold = {}
        self.low = {}
        self.ready = set()
        self.finished = False
        self.flushed = set()
        self.review = self.forced = self.chunk = None

    def bind(self, pd, graph, store, p_live, d_live, clocks, slots, timeline, options):
        from ifsim.planner import predict

        self.pd, self.graph, self.store = pd, graph, store
        self.f = store.fabric
        self.timeline, self.clocks = timeline, clocks
        self.live = {"P": p_live, "D": d_live}
        self.units = {"P": self.f.p, "D": self.f.d}
        self.rule = self.cfg.pd_scaling or PDScaling(len(p_live), len(d_live))
        self.minimum = {"P": self.rule.min_p, "D": self.rule.min_d}
        self.slots = {"P": min(self.f.p.plan.batch, self.cfg_p_budget), "D": slots}
        self.target = {"P": self.rule.target_p or self.slots["P"], "D": self.rule.target_d or slots}
        self.members = {group[0].id: group for group in graph.members.values()}
        self.weights = {}
        self.options = options
        self.deadlines = deque(
            [self.cfg.warmup_ms, self.cfg.warmup_ms + self.cfg.duration_ms / 2, self.cfg.horizon]
        )
        reserved = sum(t.reserved for t in self.users.values())
        for side, live in self.live.items():
            if self.minimum[side] > len(live) or self.target[side] > self.slots[side]:
                raise Incompatible("PD minimum or target exceeds capacity")
            if reserved > self.slots[side] or (
                reserved == self.slots[side] and any(not t.reserved for t in self.users.values())
            ):
                raise Incompatible("PD tenant reservations exceed batch")
            for i in range(self.minimum[side]):
                self.ready.add((side, i))
            if len(live) > self.minimum[side] or self.cfg.role_pool:
                unit = self.units[side]
                opts = dict(options)
                if side == "P":
                    opts.update(execution_profile=pd.prefill_profile)
                if opts.get("moe"):
                    from ifsim.operators.moe import MoEConfig

                    moe = opts["moe"]
                    opts["moe"] = replace(
                        MoEConfig(**moe) if isinstance(moe, dict) else moe, hot_stride=0, hot_schedule=()
                    )
                probe = predict(
                    store.model,
                    replace(unit.plan, batch=1),
                    device=unit.device,
                    prompt=1,
                    output=1,
                    topology=pd.prefill_topology if side == "P" else self.topology,
                    **opts,
                )
                if not probe.fits:
                    raise Incompatible("weights exceed HBM")
                self.weights[side] = [
                    s.weights for s in probe.stages for _ in range(unit.plan.cards // unit.plan.pp)
                ]
        self.locations()

    def locations(self):
        self.store.locations = [
            (i, rank) for side, i in sorted(self.ready) if side == "P" for rank in range(self.store.ep)
        ]

    def event(self, kind, **kw):
        if self.pd.trace:
            self.timeline.append(dict(kind=kind, at_ms=self.now, **kw))

    def queued(self):
        return sum(map(len, self.queues.values()))

    def arrive(self, j):
        self.expire()
        self.jobs[j.req.id] = j
        self.enqueue(self.users[self.owners[j.req.id]], j.req)

    def report(self, r, status, **extra):
        Replay.report(self, r, status, **extra)
        self.drops.add(r.id)
        self.skip += len(self.members[r.id])

    def done(self, k):
        if self.review:
            self.review.done.add(k)
        self.active[self.owners[k]] -= 1

    def available(self, side, i, j, live, rank=0):
        if (side, i) not in self.ready:
            return False
        local = Counter(self.owners[x.req.id] for x in live if side == "D" or x.first is None)
        held = sum(
            max(0, t.reserved - local[t.name]) for t in self.users.values() if t.name != self.owners[j.req.id]
        )
        return sum(local.values()) + held < self.slots[side]

    def select(self, waiting, route):
        # In-flight workflows retain precedence, but an unavailable D slot
        # must not block an unrelated one-token prompt.
        for j in waiting:
            choice = route(j)
            if choice:
                waiting.remove(j)
                return j, choice
        order = []
        for name, q in self.queues.items():
            t = self.users[name]
            if not q or (t.max_active and self.active[name] >= t.max_active):
                continue
            r, tag, _ = q[0]
            key = {"priority": -t.priority, "fair": tag, "fcfs": r.arrival_ms}[self.cfg.policy]
            order.append((key, r.arrival_ms, name))
        for _, _, name in sorted(order):
            q = self.queues[name]
            j = self.jobs[q[0][0].id]
            choice = route(j)
            if choice:
                _, tag, _ = q.popleft()
                self.virtual = max(self.virtual, tag)
                self.active[name] += 1
                return j, choice
        return None, None

    def tokens(self, at, lane, delivered=True):
        if self.cfg.warmup_ms <= at < self.cfg.horizon:
            self.prefilled += 0 if lane.decode else lane.query
            self.emitted += int(lane.emit and delivered)

    def submit(self, key, action, size, demand, job=None, node=0, deps=()):
        marker = job or SimpleNamespace(req=SimpleNamespace(id=str(key)))
        (task,) = self.f.submit(marker, action, node, size, [demand], set(deps), self.now)
        return task

    def load(self, key, fraction=1.0):
        side, i = key
        weights = self.weights[side]
        size = sum(weights)
        demand = {"storage": 1.0, ("host", side, i, 0): 1.0}
        self.f.cap["storage"] = self.cfg.storage_gbs * 1e6
        self.f.cap[("host", side, i, 0)] = self.cfg.host_gbs * 1e6
        for gpu, w in enumerate(weights):
            ep = ("read" if side == "P" else "write", i, gpu)
            if w:
                self.f.memory(demand, ep, w / size)
                self.f.link(demand, "pcie", self.f.node(ep), w / size)
        self.boot[key] = self.submit(key, "load", ceil(size * fraction), demand)

    def copy(self, src, dst, action, limit):
        if isinstance(src, int):
            return sum(self.copy((src, r), (dst, r), action, limit) for r in range(self.store.ep))
        s = self.store
        origin, target = src, dst
        dest = s.sites[target]
        n = 0
        for e in sorted(s.sites[origin].values(), key=lambda e: (s.tree.depth[e.node], -e.uses, -e.stamp)):
            if n >= limit or sum(v.tier == 0 for v in dest.values()) >= s.limit[0]:
                break
            parent = s.tree.parent[e.node]
            if e.tier or e.node in dest or (isinstance(parent, int) and parent not in dest):
                continue
            if unfinished(s.pending.get(e, ())):
                continue
            entry = Entry(e.node, 0, e.stamp, e.cost)
            task = self.submit((src, dst), action, s.size, s.peer(origin, target), node=e.node)
            e.pins += 1
            s.replicas[task] = e
            dest[e.node] = entry
            s.pending[entry] = {task}
            s.peaks["hbm"] = max(s.peaks["hbm"], sum(v.tier == 0 for v in dest.values()))
            n += 1
        return n

    def move_decode(self, i):
        if not self.rule.migrate or ("write", i) in self.clocks:
            return
        live = self.live["D"]
        unit = self.units["D"]
        for job in list(live[i]):
            if (
                job in self.moving
                or job.ready is None
                or job in self.store.returning
                or job.generated >= job.req.output
            ):
                continue
            targets = [
                k
                for k, v in enumerate(live)
                if self.available("D", k, job, [x for x in v if x.dr == job.dr], job.dr)
                and (not self.cfg.role_pool or not self.hybrid(k))
            ]
            if not targets:
                continue
            target = min(targets, key=lambda k: len(live[k]))
            length = job.req.prompt + job.generated - 1
            length = min(length, self.store.model.window or length)
            from ifsim.model.architecture import serving_layers
            info = reshard_kv(
                self.store.model,
                unit.plan,
                unit.plan,
                length,
                device=unit.device,
                custom=serving_layers(self.store.model,unit.plan,self.options),
                kv_dtype=self.options.get("kv_dtype", "bf16"),
                kv_group_size=self.options.get("kv_group_size"),
                routes=[(job.dr, job.dr, 1)],
            )
            demand = {}
            for flow in info["flows"]:
                a = ("write", i, flow["src"])
                b = ("write", target, flow["dst"] - info["target_offset"])
                f = flow["bytes"] / info["bytes"]
                self.f.memory(demand, a, f)
                self.f.memory(demand, b, f)
                self.f.connect(demand, a, b, f)
            task = self.submit((i, target), "migrate", info["bytes"], demand, job)
            live[target].append(job)
            self.moving[job] = (task, target)
            self.event("move_decode", id=job.req.id, source=i, target=target, tokens=length)

    def scale(self, waiting):
        selected = None
        if self.forced is not None:
            from .review import apply
            selected = apply(self,self.forced)
            if not selected:
                self.tick = self.now + self.cfg.scale_interval_ms
                return
        elif self.review:
            if self.now+EPS >= self.cfg.horizon:
                self.tick = inf
                return
            selected = self.review.split(self,waiting)
        queued = [j.req for j in waiting] + [r for q in self.queues.values() for r, _, _ in q]
        for side, live in self.live.items():
            demand = sum(len(v) for v in live) + sum(side == "P" or r.output > 1 for r in queued)
            if side == "D":
                demand -= len(self.moving)
            wanted = max(self.minimum[side], min(len(live), ceil(demand / self.target[side])))
            if selected:
                wanted = selected["PD".index(side)]
            present = sorted(k for k in self.ready | self.boot.keys() | self.cold.keys() if k[0] == side)
            if wanted >= len(present):
                self.low.pop(side, None)
            if wanted > len(present):
                free = [
                    (side, i)
                    for i in range(len(live))
                    if (side, i) not in present and (side, i) not in self.retiring
                ]
                for key in free[: wanted - len(present)]:
                    self.cold[key] = self.now + self.cfg.startup_ms
                    self.scale_counts["starts"] += 1
                    self.totals[side + "_starts"] += 1
                    self.event("scale_out", pool=side, worker=key[1])
            elif wanted < len(present):
                since = self.low.setdefault(side, self.now)
                if self.now - since + EPS >= self.cfg.idle_ms:
                    eligible = [k for k in present if k in self.ready]
                    # Keep at least the warm floor online during startup.
                    count = min(len(present) - wanted, len(eligible) - self.minimum[side])
                    for key in sorted(eligible, key=lambda k: (len(live[k[1]]), -k[1]))[: max(0, count)]:
                        self.ready.remove(key)
                        self.retiring.add(key)
                        self.event("retire", pool=side, worker=key[1])
                    self.low.pop(side, None)
        self.tick = self.now + self.cfg.scale_interval_ms
        self.locations()

    def settle_moves(self):
        for job, (task, target) in list(self.moving.items()):
            if task.end is not None:
                self.live["D"][job.d].remove(job)
                job.d = target
                self.totals["migration_count"] += 1
                self.event("move_complete", id=job.req.id, target=target)
                del self.moving[job]

    def cleanup(self):
        self.settle_moves()
        for key, task in list(self.boot.items()):
            if task.end is not None:
                side, i = key
                if side == "P" and self.rule.warm_blocks:
                    left = self.rule.warm_blocks
                    for src, _ in self.store.locations:
                        left -= self.copy(src, i, "warm", left)
                self.ready.add(key)
                self.event("ready", pool=side, worker=i)
                del self.boot[key]
        self.locations()

    def drain(self):
        for side, i in sorted(self.retiring):
            unit = self.units[side]
            pair = ("read" if side == "P" else "write", i)
            if side == "D":
                self.move_decode(i)
            if self.live[side][i] or pair in self.clocks:
                continue
            if any(any(isinstance(k, tuple) and k[:2] == pair for k in task.demand) for task in self.f.tasks):
                continue
            if side == "P":
                if any(j.p == i and j.req.generated_ids for jobs in self.live["D"] for j in jobs):
                    continue
                site = (i, 0)
                blocks = self.store.sites[site]
                if any(e.pins or unfinished(self.store.pending.get(e, ())) for e in blocks.values()):
                    continue
                if self.rule.migrate and blocks and i not in self.flushed:
                    self.flushed.add(i)
                    dst = min(self.store.locations, key=lambda s: len(self.store.sites[s]))
                    if self.copy(i, dst[0], "handoff", len(blocks)):
                        continue
                self.totals["retired_blocks"] += len(blocks)
                for e in blocks.values():
                    self.store.pending.pop(e, None)
                blocks.clear()
                self.flushed.discard(i)
            self.retiring.remove((side, i))
            self.scale_counts["stops"] += 1
            self.totals[side + "_stops"] += 1
            self.event("stop", pool=side, worker=i)
            unit.graphs.pop(i, None)
            unit.steps.pop(i, None)
            unit.pools.pop(i, None)

    def expire(self):
        for q in self.queues.values():
            while q and q[0][2] <= self.now + EPS:
                r = q.popleft()[0]
                self.report(r, "timeout", queue_ms=self.now - r.arrival_ms)

    def update(self, waiting, n):
        self.cleanup()
        self.expire()
        while self.deadlines and self.deadlines[0] <= self.now + EPS:
            self.deadlines.popleft()
        if n + self.skip == len(self.graph.trace) and self.now + EPS >= self.cfg.horizon:
            self.finished = True
            self.cold.clear()
        if not self.finished and self.now + EPS >= self.tick:
            self.scale(waiting)
        for key, start in list(self.cold.items()):
            if start <= self.now + EPS:
                del self.cold[key]
                self.load(key)
        self.drain()

    def next_event(self):
        return min(
            [
                inf if self.finished else self.tick,
                *self.deadlines,
                *self.cold.values(),
                *(q[0][2] for q in self.queues.values() if q),
            ]
        )

    def advance(self, dt):
        allocated = self.ready | self.retiring | self.cold.keys() | self.boot.keys()
        self.peak_workers = max(self.peak_workers, len(allocated))
        for side, unit in self.units.items():
            n = sum(k[0] == side for k in allocated)
            self.totals[side + "_peak"] = max(self.totals[side + "_peak"], n)
            ms = dt * n * unit.plan.cards
            self.card_ms += ms
            self.totals[side + "_card_ms"] += ms
            self.cost += ms * (self.pd.prefill_hourly if side == "P" else self.pd.decode_hourly) / 3600000
        self.account_queue(dt)

    def account_queue(self, dt):
        if self.cfg.warmup_ms <= self.now < self.cfg.horizon:
            q = self.queued()
            self.queue_area[int(self.now >= self.cfg.warmup_ms + self.cfg.duration_ms / 2)] += q * dt
            self.qmax = max(self.qmax, q)
            self.busy += dt * len(self.clocks)

    def result(self, reports, ttft, gap, payload):
        self.node_reports = reports
        graph = self.graph
        graph.members = {k: v for k, v in graph.members.items() if v[0].id not in self.drops}
        rows = {x["id"]: x for x in reports}
        graph.tool_info = {k: v for k, v in graph.tool_info.items() if k in rows}
        missed = set()
        for x in reports:
            k = x["id"]
            x.update(tenant=self.owners[k], seed=self.seed)
            if (
                x["ttft_ms"] > min(graph.nodes[k].ttft_budget_ms or inf, ttft or inf) + EPS
                or (x["max_gap_ms"] or 0) > (gap or inf) + EPS
            ):
                missed.add(k)
        tasks = graph.summarize(reports, missed, self.now, self.cost)
        for task in tasks["tasks"]:
            root = rows[task["id"]]
            ns = [rows[k] for k in task["nodes"]]
            self.reports.append(
                dict(
                    **task,
                    seed=self.seed,
                    tenant=root["tenant"],
                    status="completed",
                    arrival_ms=task["start_ms"],
                    queue_ms=root["queue_ms"],
                    ttft_ms=root["ttft_ms"],
                    max_gap_ms=max(x["max_gap_ms"] or 0 for x in ns),
                    prompt=sum(x["prompt_tokens"] for x in ns),
                    output=sum(graph.nodes[k].output for k in task["nodes"]),
                    cache_hit_tokens=sum(x["cache_hit_tokens"] for x in ns),
                )
            )
        self.backlog = [
            sum(x["arrival_ms"] < t <= x["end_ms"] for x in self.reports)
            for t in (self.cfg.warmup_ms, self.cfg.horizon)
        ]
        result = self.summary()
        result.update(
            cost=self.cost + tasks["tool_cost"],
            tool_cost=tasks["tool_cost"],
            pd_bytes=payload,
            link_bytes=dict(self.f.bytes),
            **self.totals,
        )
        for name in ("warm", "handoff", "load", "migrate"):
            result[name + "_bytes"] = self.f.stats[name + "_bytes"]
        result["loaded_bytes"] = result["load_bytes"]
        for side in ("P", "D"):
            for key in ("starts", "stops", "peak", "card_ms"):
                result.setdefault(side + "_" + key, 0)
        result["tool_stats"] = tasks["tool_stats"]
        result["cache_tokens"] = {k: self.store.stats[k + "_tokens"] for k in ("hbm", "dram", "nvme", "peer")}
        result["peak_bytes"] = max(self.f.p.peak, self.f.d.peak)
        result["migration_count"] = self.totals["migration_count"]
        return result


@dataclass
class OpenPDResult:
    plan: Plan
    pd: PDConfig
    traffic: TrafficConfig
    cards: int
    fits: bool
    metrics: dict
    requests: list
    timeline: list
    tasks: list


def simulate_pd(
    traffic, model, plan, device, topology, prompt, output, pd, prefix_cache, requests, agent, **options
):
    cfg = TrafficConfig(**traffic) if isinstance(traffic, dict) else traffic
    if not isinstance(cfg, TrafficConfig):
        raise TypeError("expected TrafficConfig")
    pd = PDConfig(**pd) if isinstance(pd, dict) else pd
    cache = (
        PrefixCacheConfig(**prefix_cache)
        if isinstance(prefix_cache, dict)
        else prefix_cache or PrefixCacheConfig()
    )
    if not isinstance(pd, PDConfig) or not isinstance(cache, PrefixCacheConfig):
        raise TypeError("expected PDConfig and PrefixCacheConfig")
    if cfg.pd_scaling and (
        pd.prefill_instances < cfg.pd_scaling.min_p or pd.decode_instances < cfg.pd_scaling.min_d
    ):
        raise Incompatible("PD cap below warm floor")
    if cfg.min_replicas != 1 or cfg.max_replicas != 1 or cfg.target_slots is not None:
        raise ValueError("use pd_scaling and PD instance caps instead of single-pool replica controls")
    controller = Gateway
    if cfg.role_pool:
        from ifsim.serving.role_pool import RoleGateway, physical_layout

        pd = physical_layout(pd, plan, device, topology, options, cfg)
        controller = RoleGateway
    elif cfg.pd_scaling and max(plan.dp, plan.ep, pd.prefill_plan.dp, pd.prefill_plan.ep) > 1:
        raise ValueError("use role_pool for elastic DP/EP groups")
    if pd.concurrency:
        raise ValueError("open arrivals cannot use PD concurrency")
    cache = replace(cache, topology=cache.topology or {}, trace=cfg.trace or pd.trace or cache.trace)
    if not pd.prefill_hourly and not pd.decode_hourly:
        pd = replace(pd, prefill_hourly=cfg.gpu_hourly, decode_hourly=cfg.gpu_hourly)
    cards = plan.cards * pd.decode_instances + pd.prefill_plan.cards * pd.prefill_instances
    if cfg.role_pool:
        cards = len(cfg.role_pool.initial) * plan.cards
    runs, events, reports, tasks = [], [], [], []
    for seed in cfg.seeds:
        from ifsim.planner.pricing import active as audit
        if audit.get():
            audit.get()["arrival_seed"]=seed
        trace, owners, info = workload(cfg, seed, prompt, output, cache, requests, agent)
        ctrl = controller(cfg, seed, owners)
        ctrl.shape = prompt, output
        from ifsim.planner.integration import current
        if current() and current().control:
            from .review import Review
            if cfg.role_pool and not cfg.role_pool.mpc:
                raise ValueError("role review requires MPC")
            if "future" in (cache.policy, cache.prefetch_policy):
                raise ValueError("online control cannot use future cache hints")
            ctrl.review = Review(current().control,model,plan,device,topology,options,requests,agent)
        ctrl.cfg_p_budget = options["max_num_batched_tokens"] or model.context
        ctrl.topology = topology
        stats = run_pd(
            model,
            plan,
            pd,
            device,
            topology,
            prompt,
            output,
            trace,
            prefix_cache=cache,
            tool_info=info,
            service=ctrl,
            **options,
        )
        if ctrl.review:
            stats["control"] = ctrl.review.records
        good = sum(x.get("met", False) for x in ctrl.reports)
        stats["cost_per_good_request"] = stats["cost"] / good if good else None
        completed = [
            x
            for x in ctrl.reports
            if x["status"] == "completed" and cfg.warmup_ms <= x["arrival_ms"] < cfg.horizon
        ]
        stats["hit_rate"] = sum(x["cache_hit_tokens"] for x in completed) / max(
            1, sum(x["prompt"] for x in completed)
        )
        runs.append(stats)
        reports.extend(ctrl.node_reports)
        tasks.extend(ctrl.reports)
        events.extend(dict(e, seed=seed) for e in ctrl.timeline)
    cohort = [x for x in tasks if cfg.warmup_ms <= x["arrival_ms"] < cfg.horizon]

    def describe(rows):
        completed = [x for x in rows if x["status"] == "completed"]
        tokens = sum(x["prompt"] for x in completed)
        return {
            "counts": dict(Counter(x["status"] for x in rows)),
            "arrivals": len(rows),
            "success_rate": sum(x.get("met", False) for x in rows) / max(1, len(rows)),
            "hit_rate": sum(x["cache_hit_tokens"] for x in completed) / max(1, tokens),
            "latency_ms": distribution(x["latency_ms"] for x in completed),
            "queue_ms": distribution(x.get("queue_ms") for x in rows),
            "ttft_ms": distribution(x["ttft_ms"] for x in completed),
        }

    m = describe(cohort)
    from ifsim.planner.integration import current
    if current():
        m['integrated'] = current().describe()
        m['tpot_ms'] = distribution(x['tpot_ms'] for x in reports if cfg.warmup_ms <= x['arrival_ms'] < cfg.horizon)
    m.update(
        runs=runs,
        sustainable=all(s["sustainable"] for s in runs),
        cost=sum(s["cost"] for s in runs),
        cache=asdict(cache),
        tenants={t.name: describe([x for x in cohort if x["tenant"] == t.name]) for t in cfg.tenants},
    )
    good = sum(x.get("met", False) for x in tasks)
    m["cost_per_good_request"] = m["cost"] / good if good else None
    for k in ("offered_qps", "completed_qps", "good_qps", "input_tps", "output_tps", "mean_queue"):
        m[k] = sum(x[k] for x in runs) / len(runs)
    return OpenPDResult(plan, pd, cfg, cards, True, m, reports, events, tasks)


def search_open(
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
    pd,
    prefix_cache,
    cache_configs,
    pd_prefill_plans,
    pd_routings,
    min_cache_hit_rate,
    max_cache_hbm_bytes,
    dp_sizes,
    ep_sizes,
    **other,
):
    from ifsim.planner import predict

    if any(x is not None for x in other.values()):
        raise ValueError(
            "unsupported PD traffic axes: " + ", ".join(k for k, v in other.items() if v is not None)
        )
    if objective not in ("sustainable_qps", "goodput", "throughput", "latency", "cost"):
        raise ValueError("invalid PD traffic objective")
    opts = dict(kwargs)
    cfg = opts.pop("traffic")
    if isinstance(cfg, dict):
        cfg = TrafficConfig(**cfg)
    if isinstance(pd, dict):
        pd = PDConfig(**pd)
    if cache_configs is not None and (not cache_configs or prefix_cache is not None):
        raise ValueError("provide one fixed cache or nonempty sweep")
    caches = [
        PrefixCacheConfig(**v) if isinstance(v, dict) else v or PrefixCacheConfig()
        for v in cache_configs or [prefix_cache]
    ]
    if len({v.shared_tokens for v in caches}) > 1:
        raise ValueError("same prefix workload required")
    rates = opts.pop("qps_values", [cfg.qps])
    cfg, caps = search_limits(opts, cfg)
    if max_cache_hbm_bytes is not None and (type(max_cache_hbm_bytes) is not int or max_cache_hbm_bytes < 0):
        raise ValueError("invalid prefix HBM bound")
    if (objective == "cost" or caps["max_cost_per_request"]) and not (
        pd.prefill_hourly or pd.decode_hourly or cfg.gpu_hourly
    ):
        raise ValueError("cost search requires GPU prices")
    if min_cache_hit_rate is not None and not 0 <= min_cache_hit_rate <= 1:
        raise ValueError("invalid cache hit target")
    if chunk_sizes and opts.get("prefill_chunk_size"):
        raise ValueError("choose fixed chunk or sweep")
    for key, value in (("target_ttft_ms", max_ttft_ms), ("target_tpot_ms", max_tpot_ms)):
        if value is not None:
            opts[key] = min(value, opts.get(key) or inf)
    policies = opts.pop("pool_policies", [cfg.role_pool])
    if not isinstance(policies, (list, tuple)) or any(v is None for v in policies if policies != [None]):
        raise ValueError("pool_policies must be a list of role configurations")
    axes = [rates, batches, caches, policies]
    for values, base in [
        (dp_sizes, 1),
        (ep_sizes, 1),
        (tp_sizes, 1),
        (pp_sizes, 1),
        (cp_sizes, 1),
        (pcp_sizes, 1),
        (dcp_sizes, 1),
        (chunk_sizes, opts.get("prefill_chunk_size")),
        (pd_prefill_plans, pd.prefill_plan),
        (pd_routings, pd.route_policy),
    ]:
        axes.append([base] if values is None else values)
    if not all(axes):
        raise ValueError("empty PD search sweep")
    rows = []
    for q, b, cache, policy, dp, ep, tp, pp, cp, pcp, dcp, chunk, source, route in product(*axes):
        if max_cache_hbm_bytes is not None and cache.hbm_bytes > max_cache_hbm_bytes:
            continue
        source = Plan(**source) if isinstance(source, dict) else source
        plan = Plan(dp=dp, ep=ep, tp=tp, pp=pp, batch=b, cp=cp, pcp=pcp, dcp=dcp)
        traffic = replace(cfg, qps=q, role_pool=policy)
        if traffic.role_pool:
            used = len(traffic.role_pool.initial) * plan.cards
            if used > cards or (used != cards and not pd.allow_unused):
                continue
            if not pd_prefill_plans:
                source = plan
        for np in [1] if traffic.role_pool else range(1, cards // source.cards + 1):
            nd, extra = divmod(cards - np * source.cards, plan.cards)
            if traffic.role_pool:
                nd, extra = 1, 0
            if extra and not pd.allow_unused:
                continue
            for n in range(1 if pd.allow_unused else max(1, nd), nd + 1):
                layout = replace(
                    pd, prefill_plan=source, prefill_instances=np, decode_instances=n, route_policy=route
                )
                try:
                    row = predict(
                        model,
                        plan,
                        traffic=traffic,
                        pd=layout,
                        prefix_cache=cache,
                        **dict(opts, prefill_chunk_size=chunk),
                    )
                except Incompatible:
                    continue
                m = row.metrics
                if not meets_limits(m, cfg, caps, min_cache_hit_rate or 0):
                    continue
                m["prefill_chunk_size"] = chunk
                rows.append(row)

    def score(row):
        m = row.metrics["search_metrics"]
        primary = {
            "sustainable_qps": -row.traffic.qps,
            "goodput": -m["good_qps"],
            "throughput": -m["output_tps"],
            "cost": m["cost_per_good_request"],
            "latency": m["latency_ms"]["p99"],
        }
        return primary[objective], -m["good_qps"], m["cost_per_good_request"], m["latency_ms"]["p99"]

    return sorted(rows, key=score)
