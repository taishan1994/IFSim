"""Event-driven heterogeneous prefill/decode deployment on two GPU pools."""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count, product
from math import ceil, inf, isfinite

from ifsim.hardware.device import DEVICES, Device
from ifsim.distributed.plan import Plan
from ifsim.serving.continuous import Lane, Request, distribution
from ifsim.hardware.core import dimensions, positive
from ifsim.execution_engine.cuda import as_cuda_config, price_round
from ifsim.execution_engine.graph_pool import GraphPool
from ifsim.serving.pd_resources import RoundClock, arbitrate
from ifsim.distributed.reshard import reshard_kv
from ifsim.serving.prefix_cache import PrefixCacheConfig, PrefixStore
from ifsim.serving.joint_cache import JointStore
from ifsim.serving.agent import AgentGraph
from ifsim.distributed.cache_fabric import CacheFabric
from ifsim.serving.schedule import Incompatible
from ifsim.distributed.topology import Topology

ROUND_ENGINE = object()
KERNEL_ENGINE = object()
ROUTES = ("least_loaded", "round_robin", "earliest_finish", "cache_aware")
EPS = 1e-10


@dataclass(frozen=True)
class PDConfig:
    prefill_device: str | Device = "b200"
    prefill_plan: Plan = Plan()
    prefill_instances: int = 1
    decode_instances: int = 1
    bandwidth_gbs: float = 50.
    send_gbs: float | None = None
    receive_gbs: float | None = None
    startup_us: float = 0.
    pipeline: bool = True
    source_slots: int | None = None
    request_count: int = 1
    concurrency: int | None = None
    prefill_topology: Topology | None = None
    prefill_profile: dict | None = None
    prefill_card_limit: int | None = None
    decode_card_limit: int | None = None
    trace: bool = False
    layerwise: bool = False
    dma_share: float | None = None
    route_policy: str = "least_loaded"
    inventory: dict | None = None
    prefill_hourly: float = 0.
    decode_hourly: float = 0.
    budget_per_hour: float | None = None
    allow_unused: bool = False

    def __post_init__(self):
        for key, typ in (("prefill_plan", Plan), ("prefill_topology", Topology),
                         ("prefill_device", Device)):
            value = getattr(self, key)
            if isinstance(value, dict):
                object.__setattr__(self, key, typ(**value))
            elif key == "prefill_device" and isinstance(value, str) and value in DEVICES:
                continue
            elif not isinstance(value, typ) and not (key == "prefill_topology" and value is None):
                raise ValueError("invalid "+key)
        dimensions(prefill_instances=self.prefill_instances, decode_instances=self.decode_instances,
                   request_count=self.request_count)
        for key in ("source_slots", "concurrency", "prefill_card_limit", "decode_card_limit"):
            if getattr(self, key) is not None:
                dimensions(**{key: getattr(self, key)})
        for rate in (self.bandwidth_gbs, self.send_gbs, self.receive_gbs):
            if rate is not None:
                positive(bandwidth=rate)
        if self.bandwidth_gbs is None or not 0 <= self.startup_us < inf:
            raise ValueError("invalid PD network parameters")
        if type(self.pipeline) is not bool or type(self.trace) is not bool:
            raise ValueError("pipeline and trace must be boolean")
        if type(self.layerwise) is not bool or type(self.allow_unused) is not bool:
            raise ValueError("layerwise and allow_unused must be boolean")
        if self.layerwise and not self.pipeline:
            raise ValueError("layerwise requires pipeline")
        if self.route_policy not in ROUTES:
            raise ValueError("unknown PD route policy")
        if self.dma_share is not None and not 0 < self.dma_share < 1:
            raise ValueError("dma_share must lie strictly between 0 and 1")
        for rate in (self.prefill_hourly, self.decode_hourly):
            if not 0 <= rate < inf:
                raise ValueError("invalid hourly device cost")
        if self.budget_per_hour is not None:
            positive(budget=self.budget_per_hour, p=self.prefill_hourly, d=self.decode_hourly)
        if self.inventory is not None:
            if not isinstance(self.inventory, dict) or any(
                    name not in DEVICES or type(n) is not int or n < 0 for name, n in self.inventory.items()):
                raise ValueError("inventory requires built-in devices and nonnegative counts")


@dataclass
class PDResult:
    plan: Plan
    pd: PDConfig
    cards: int
    elapsed_ms: float
    input_tps: float
    output_tps: float
    requests_per_s: float
    ttft_ms: float
    tpot_ms: float | None
    peak_bytes: float
    metrics: dict
    requests: list
    timeline: list
    ttft_slo: dict
    tpot_slo: dict
    joint_slo: dict
    fits: bool = True


@dataclass(eq=False)
class Job:
    req: Request
    arrival: float
    local: bool = False
    pr: int = 0
    dr: int = 0
    p: int = -1
    d: int = -1
    start: float = 0.
    history: int = 0
    first: float | None = None
    last: float = 0.
    generated: int = 0
    pending: int = 0
    ready: float | None = None
    worst: float = 0.
    first_gap: float | None = None
    token_ms: list | None = None
    decode_wait: float | None = None
    payload: int = 0
    overlap: float = 0.
    cache_ready: float = 0.
    hit: int = 0
    published: int = 0
    write_end: float = 0.
    pinned: list | None = None
    hit_tiers: dict | None = None


def fair_rates(demands, capacities):
    """Max-min fair byte rates. Each demand maps resource to units per byte."""
    rates = [0.]*len(demands)
    remaining = dict(capacities)
    active = set(range(len(rates)))
    while active:
        weights = defaultdict(float)
        for i in active:
            for key, value in demands[i].items():
                weights[key] += value
        delta, bottleneck = min(((remaining[k]/w, k) for k, w in weights.items() if w),
                                key=lambda x: x[0])
        for k, w in weights.items():
            remaining[k] = max(0., remaining[k]-delta*w)
        for i in active:
            rates[i] += delta
        active = {i for i in active if not demands[i].get(bottleneck)}
    return rates


class Compute:
    """Share the continuous Planner's round evaluator, keeping CUDA state per worker."""
    def __init__(self, model, plan, options, device, topology, detailed):
        from ifsim.planner import predict
        self.plan = plan
        self.depth = model.layers
        self.stalls = defaultdict(float)
        self.port_stalls = defaultdict(float)
        self.device = device
        self.cuda = options.get("cuda")
        if isinstance(self.cuda, dict):
            self.cuda = as_cuda_config(self.cuda)
        self.graphs = defaultdict(set)
        from ifsim.planner.integration import current
        policy=current()
        self.network=policy.network if policy else None
        self.network_rate=1-self.network.nic_reserved if self.network else 1
        self.topology=topology
        self.hbm_gbs=device.bandwidth*(1-policy.events.hbm_reserved if policy and policy.events else 1)
        arena=policy.arena if policy else None
        capacity=device.gib*2**30
        if arena and arena.capacity_bytes:
            capacity=min(capacity,arena.capacity_bytes)
        self.capacity=capacity
        self.pools = defaultdict(lambda: GraphPool(self.cuda, plan.pp, plan.ep, capacity, arena))
        self.steps = defaultdict(int)
        self.peak = 0
        self.busy = 0.
        self.algorithm = options.get("cp_algorithm", "ring")
        self.evaluate = predict(model, plan, device=device, topology=topology,
                                requests=KERNEL_ENGINE if detailed else ROUND_ENGINE, **options)
        # Identical lane shapes share numerical costs, never live CUDA or routing state.
        self.cached = None
        from ifsim.planner.pricing import active as pricing_audit
        bound_cache = ((pricing_audit.get() or {}).get("round_work") or (pricing_audit.get() or {}).get("inputs")
                       or policy and (policy.routing or policy.transactions and policy.transactions.state != "phase"))
        if not bound_cache and not detailed and plan.ep == 1 and not self.cuda and not options.get("moe") and not options.get("kernel_details"):
            @lru_cache(maxsize=4096)
            def cached(shapes, pages, paused):
                group = [Lane(str(i), *shape, 0) for i, shape in enumerate(shapes)]
                bill = self.evaluate([(group, pages, paused)], 1, self.algorithm)
                if bill is None:
                    return None
                return {k: bill[k] for k in ("ms", "peak_bytes", "tokens", "ops_ms", "graph","integrated","integrated_memory","integrated_trace") if k in bill}
            self.cached = cached

    def price(self, worker, parts):
        self.steps[worker] += 1
        if self.cached:
            lanes, pages, paused = parts[0]
            cost = self.cached(tuple((x.history, x.query, x.decode, x.emit) for x in lanes), pages, paused)
        else:
            self.evaluate.replica = worker
            cost = self.evaluate(parts, self.steps[worker], self.algorithm)
        if cost is None:
            raise Incompatible("PD instance out of memory")
        if self.cuda:
            seen = self.graphs[worker]
            price_round(self.cuda, cost, parts, seen)
            if "_stage_memory" in cost:
                pool = self.pools[worker]
                if not pool.price(cost):
                    raise Incompatible("PD graph pool out of memory")
                pool.commit(cost["_pool_pending"])
            seen.add(cost["_graph_key"])
        if "_cache_pending" in cost:
            from ifsim.hardware.cache_state import commit
            commit(cost)
        self.peak = max(self.peak, cost["peak_bytes"])
        self.busy += cost["ms"]
        return cost


def run_pd(model, plan, pd, device, topology, prompt, output, requests,
           target_ttft_ms, target_tpot_ms, prefill_chunk_size, max_num_batched_tokens,
           sliding_window, prefix_cache=None, agent=None, agent_slots=None, tool_info=None, service=None, **options):
    cache = PrefixCacheConfig(**prefix_cache) if isinstance(prefix_cache, dict) else prefix_cache
    if cache is not None and not isinstance(cache, PrefixCacheConfig):
        raise ValueError("expected PrefixCacheConfig")
    unified = pd is None
    cfg = PDConfig(**pd) if isinstance(pd, dict) else pd
    if unified:
        cfg = PDConfig(prefill_plan=plan, prefill_device=device, prefill_topology=topology,
                       prefill_profile=options.get("execution_profile"), trace=cache.trace, prefill_hourly=cache.gpu_hourly,
                       route_policy=cache.route_policy, source_slots=plan.batch)
    elif isinstance(cfg, PDConfig) and cache and cache.trace:
        cfg = replace(cfg, trace=True)
    if not isinstance(cfg, PDConfig):
        raise ValueError("expected PDConfig or dict")
    if cfg.route_policy == "cache_aware" and not cache:
        raise ValueError("cache_aware routing requires prefix_cache")
    if sliding_window is not None:
        if type(sliding_window) is not int or sliding_window < 0:
            raise ValueError("invalid sliding window")
        model = replace(model, window=sliding_window)
    for value in (target_ttft_ms, target_tpot_ms):
        if value is not None:
            positive(target=value)
    for value in (prefill_chunk_size, max_num_batched_tokens):
        if value is not None:
            dimensions(tokens=value)
    for key, default in dict(prefix=0, cached_tokens=0, kv_source=None, reshard_startup_us=0.,
                             decode_batch=0, decode_history=0, decode_steps=None, serving=None,
                             max_cache_pages=None, cp_chunk_sizes=None, logits_to_keep=1,
                             scheduling_policy="fcfs", preemption="recompute", ep_policy="least_loaded",
                             closed_loop=False).items():
        if options.pop(key, default) != default:
            raise ValueError("PD uses its own admission and cache policy, incompatible with "+key)
    if options.get("cp_algorithm") == "auto":
        raise ValueError("PD requires a fixed context layout")
    if requests is None:
        trace = [Request(str(i), prompt, output) for i in range(cfg.request_count)]
    else:
        trace = [Request(**r) if isinstance(r, dict) else r for r in requests]
        if cfg.concurrency is not None:
            raise ValueError("explicit PD arrivals cannot use synthetic concurrency")
    if (not trace and not service) or len({r.id for r in trace}) != len(trace):
        raise ValueError("expected nonempty trace with unique IDs")
    joint_cache = bool(cache and cache.topology)
    if any(r.needs_graph for r in trace) and not joint_cache:
        raise ValueError("turn chains and generated cache blocks require a cache topology")
    if agent_slots and not joint_cache:
        raise ValueError("agent requires topology")
    graph = AgentGraph(trace)
    from ifsim.planner.pricing import active as prediction
    if (prediction.get() or {}).get("inputs"):
        ends=prediction.get()["inputs"][2]
        ends.update({r.id:r.prompt+r.output-1 for r in graph.trace})
    graph.tool_info = tool_info or {}
    pending_nodes = {nodes[0].id:len(nodes) for nodes in graph.members.values()}
    owners = {r.id:nodes[0].id for nodes in graph.members.values() for r in nodes}
    trace, roots = graph.trace, graph.roots
    if any(r.prompt+r.output > model.context for r in trace):
        raise Incompatible("PD request exceeds model context")
    if options.get("kernel_details") and not cfg.trace:
        raise ValueError("PD kernel details require trace=true")
    if cfg.concurrency and cfg.concurrency > len(trace):
        raise ValueError("concurrency exceeds request_count")
    p_plan = cfg.prefill_plan
    from ifsim.model.architecture import serving_layers
    custom=serving_layers(model,plan,options)
    has_state=any(tag=="linear_attention" for _,tag in custom) if custom else model.gdn_layers
    if not custom and not model.experts and max(p_plan.ep, plan.ep) > 1:
        raise Incompatible("EP requires a routed model")
    pooled = bool(service and service.cfg.role_pool)
    np, nd = cfg.prefill_instances, cfg.decode_instances
    if pooled:
        np = nd = len(service.cfg.role_pool.initial)
    if ((cfg.prefill_card_limit and np*p_plan.cards > cfg.prefill_card_limit) or
            (cfg.decode_card_limit and nd*plan.cards > cfg.decode_card_limit)):
        raise Incompatible("PD instance count exceeds inventory")
    src = DEVICES[cfg.prefill_device] if isinstance(cfg.prefill_device, str) else cfg.prefill_device
    raw_spec = options.pop("_speculation",None)
    spec = None
    if raw_spec:
        from .pd_spec import Pool
        spec = Pool(raw_spec,model,replace(plan,dp=1),device,options,options.get("block",1),
                    trace,max_num_batched_tokens or model.context)
    draft_cards = spec.cards if spec else 0
    p_opts = dict(options, execution_profile=cfg.prefill_profile)
    if spec:
        options["_speculation"] = dict(raw_spec)
        if spec.proposer:
            options["_speculation"]["draft"] = spec.proposer
        if unified or pooled:
            p_opts["_speculation"] = options["_speculation"]
    p_cards, d_cards = np*p_plan.cards, nd*plan.cards
    if unified or pooled:
        d_cards = 0
    hourly = p_cards*cfg.prefill_hourly+d_cards*cfg.decode_hourly
    if cfg.budget_per_hour is not None and hourly > cfg.budget_per_hour+EPS:
        raise Incompatible("PD hourly budget exceeded")
    if cfg.inventory is not None:
        available = defaultdict(int)
        for name, n in cfg.inventory.items():
            available[DEVICES[name]] += n
        available[src] -= p_cards
        available[device] -= d_cards
        if draft_cards:
            available[DEVICES[spec.device] if spec.device else device] -= draft_cards
        if min(available.values()) < 0:
            raise Incompatible("PD device inventory exceeded")
    np *= p_plan.dp
    nd *= plan.dp
    if cache:
        p_opts["reserve"] = options.get("reserve", 2.)+cache.hbm_bytes/2**30
        if p_opts["reserve"] >= src.gib:
            raise Incompatible("HBM prefix pool exceeds device memory")
    share = cache.topology.dma_share if joint_cache and cfg.dma_share is None else cfg.dma_share
    from ifsim.planner.integration import current
    net=current().network if current() else None
    if net and share is None:
        share=net.dma_share
        if net.paths and share is None:
            share = .5
    p = Compute(model, replace(p_plan, dp=1), p_opts, src, cfg.prefill_topology,
                cfg.layerwise or share is not None)
    d = p if unified else Compute(model, replace(plan, dp=1), p_opts if pooled else options, device, topology, share is not None)
    block = options.get("block", 1)
    budget = max_num_batched_tokens or model.context
    cap = min(prefill_chunk_size or model.context, budget)
    slots = min(plan.batch, budget)
    source_slots = cfg.source_slots or max(2, p.plan.batch)
    window = max((z.window or z.context) for z,_ in custom) if custom else model.window or model.context

    @lru_cache(maxsize=1024)
    def transfer(start, end, final, pr, dr, layer):
        return reshard_kv(model, p.plan, d.plan, end, custom=custom, row_start=start, include_state=final, layer=layer,
                          kv_dtype=options.get("kv_dtype", "bf16"), kv_group_size=options.get("kv_group_size"),
                          device=src, block=block, startup_us=cfg.startup_us+(net.startup_us if net else 0), routes=[(pr, dr, 1)])

    # A flow is one request chunk, split across its physical endpoints.
    capacities = {"fabric": cfg.bandwidth_gbs*1e6*p.network_rate}
    from ifsim.distributed.paths import demand as add_path
    from collections import Counter
    switch_bytes = Counter()
    if net and net.paths:
        capacities.update({"path/"+k: v * 1e6 for k,v in net.links})
    def pd_path(flow, info, i, k, demand, bounds):
        a, b = i*p.plan.cards + flow["src"], k*d.plan.cards + flow["dst"]-info["target_offset"]
        add_path(net, "pd", a, b, flow["bytes"]/info["bytes"], demand, bounds)
    active = []
    timeline, reports = [], []
    store = fabric = None
    if cache:
        params = (cache, model, p.plan, src, options, trace, timeline if cfg.trace else None)
        if joint_cache:
            fabric = CacheFabric(cache, p, d, np, capacities, active, params[-1], unified or pooled)
            store = JointStore(*params, fabric=fabric, workers=np, cap=cap, target=target_ttft_ms)
        else:
            store = PrefixStore(*params)
    pre_ms = dec_ms = 0.
    events, serial = [], count()
    waiting = deque()
    p_live, d_live = [[] for _ in range(np)], [[] for _ in range(nd)]
    clocks = {}
    admissions = 0
    max_p_batch = 0
    now = 0.
    peak_flows = total_bytes = 0
    network_ms = contested_ms = 0.

    def push(at, kind, data):
        heappush(events, (at, next(serial), kind, data))

    if spec:
        spec.bind(d, capacities, push)
    from .client import Online
    client = Online(current().host, push) if current() and current().host else None
    if service:
        service.slo = target_ttft_ms, target_tpot_ms
        service.bind(cfg, graph, store, p_live, d_live, clocks, slots, timeline, options)
    from ifsim.planner.meter import Meter, recording
    meter = Meter(p,d,np,nd,pooled,service,spec,0. if service else min(r.arrival_ms for r in roots)) if recording.get() else None
    clients = iter(roots)
    for _ in range(agent_slots or cfg.concurrency or len(roots)):
        req = next(clients)
        push(req.arrival_ms, "arrival", Job(req, req.arrival_ms))

    def pages(jobs, layout, prefill):
        span = block*layout.kv_ranks
        total = 0
        for j in jobs:
            length = j.req.prompt+(0 if prefill and not (unified or j.local) else j.req.output-1)
            # Only a pinned, page-aligned local prefix aliases the persistent pool.
            reused = len(j.pinned)*store.width if store and (prefill or unified) and not model.window else 0
            total += ceil((min(window, length)-reused)/span)
        return total

    from ifsim.planner.pricing import active as pricing_context
    policy=current()
    windows=policy.timeline.reservations if policy and policy.timeline else ()
    from ifsim.execution_engine.calendar import Retirement
    leases_cfg=policy.arena if policy and policy.arena and (policy.arena.retire_us or policy.arena.leases) else None
    fences=Retirement(leases_cfg) if leases_cfg else None
    pattern=(pricing_context.get() or {}).get("batches")
    launched=Counter()

    def limit(worker,pre):
        return pattern[launched[worker,pre]%len(pattern)] if pattern else None

    def launch(unit, worker, jobs, lanes, prefill):
        launched[worker,prefill]+=1
        live = (p_live if prefill else d_live)[worker]
        mixed = pooled and service.hybrid(worker)
        if unified or mixed:
            live = list(dict.fromkeys(p_live[worker]+d_live[worker]))
        attr = "pr" if prefill else "dr"
        selected = spec.expand(jobs,lanes,store) if spec else lanes
        parts = []
        for rank in range(unit.plan.ep):
            local = [j for j in live if getattr(j, "pr" if unified else attr) == rank]
            group = [x for j, x in zip(jobs, selected) if getattr(j, attr) == rank]
            reserve = pages(local, unit.plan, prefill)
            if spec:
                span = block*unit.plan.kv_ranks
                for j, x in zip(jobs, selected):
                    if x.emit > 1 and getattr(j,attr) == rank:
                        reserve += max(0,ceil(min(window,x.history+x.query)/span) -
                                       ceil(min(window,j.req.prompt+j.req.output-1)/span))
            parts.append((group, reserve, len(local)-len(group)))
        bill = unit.price(worker, parts)
        origin=(0 if prefill or unified or pooled else p_cards)+worker*unit.plan.cards
        release_time=now
        if leases_cfg:
            from ifsim.execution_engine.calendar import leases
            initial=bill
            while True:
                bill=dict(initial, integrated_memory=[dict(x) for x in initial["integrated_memory"]])
                retry=leases(bill,fences.at(origin,release_time),release_time,release_time+bill["ms"],unit.capacity)
                if retry==inf:
                    break
                release_time=retry
            unit.peak=max(unit.peak,bill["peak_bytes"])
        if store and store.layout.capture and any(store.limit) and prefill:
            from .snapshots import account
            bill = account(store, unit, jobs, lanes, bill)
        if spec:
            spec.verify(jobs,selected,bill)
        phase = "prefill" if prefill else "decode"
        if mixed and any(x.decode for x in lanes):
            phase = "mixed" if any(not x.decode for x in lanes) else "decode"
            service.totals[phase+"_rounds"] += 1
        event = dict(kind=phase, worker=worker,physical_start=origin,lease_wait_ms=release_time-now,
                     start_ms=now, isolated_ms=bill["ms"], ids=[j.req.id for j in jobs],
                     queries=[x.query for x in selected], ep_tokens=[sum(x.query for x in a) for a, _, _ in parts],
                     tokens=bill["tokens"], reserved_pages=sum(x[1] for x in parts),
                     ops_ms=bill["ops_ms"], kernels=bill.get("kernels"), cuda=bill.get("cuda"))
        if pattern:
            event["microbatch_cap"]=pattern[(launched[worker,prefill]-1)%len(pattern)]
        for field in ("routes","graph","integrated","integrated_memory","integrated_trace","inputs","speculation","rollback_ms"):
            if field in bill:
                event[field]=bill[field]
        if cfg.trace:
            timeline.append(event)
        key = ("read" if prefill else "write", worker)
        clocks[key] = RoundClock(unit, worker, jobs, lanes, bill, event, prefill and cfg.layerwise and not mixed)

    def send(j, lane, layer):
        nonlocal total_bytes
        if unified or j.local or lane.decode or j.req.output == 1 or not (cfg.pipeline or lane.emit):
            return
        lo = max(lane.history if cfg.pipeline and lane.history != j.hit else 0, j.req.prompt-window)
        end = lane.history+lane.query
        if lo >= end:
            return
        info = transfer(lo, end, lane.emit, j.pr, j.dr, layer)
        if not info["bytes"]:
            return
        j.pending += 1
        j.payload += info["bytes"]
        total_bytes += info["bytes"]
        push(now+info["startup_ms"], "network", (j, info, end, layer))
        if cfg.trace:
            timeline.append(dict(kind="send", id=j.req.id, p=j.p, d=j.d, pr=j.pr, dr=j.dr,
                                 layer=layer, start_ms=now, payload_start_ms=now+info["startup_ms"],
                                 start_token=lo, end_token=end, bytes=info["bytes"],
                                 state_bytes=info["state_bytes"], kv_bytes=info["kv_bytes"]))

    @lru_cache(maxsize=512)
    def solo(prompt_length,request_id="forecast"):
        # Isolated service estimates only. Do not advance live graph or routing state.
        def estimate(unit, lane):
            count = ceil(min(window, lane.history+lane.query)/(block*unit.plan.kv_ranks))
            parts = [([lane], count, 0)]+[([], 0, 0)]*(unit.plan.ep-1)
            cost = unit.evaluate(parts, 1, unit.algorithm)
            if not cost:
                raise Incompatible("PD isolated forecast out of memory")
            return cost["ms"]
        first = sum(estimate(p, Lane(request_id, a, min(cap, prompt_length-a), False, a+cap >= prompt_length, 0))
                    for a in range(0, prompt_length, cap))
        step = estimate(d, Lane(request_id, prompt_length, 1, True, True, 0))
        return first, step

    def route(j):
        # A P worker admits new prompts at chunk boundaries. D reserves slots at admission.
        senders, receivers = [], []
        for i, live in enumerate(p_live):
            if unified and any(x.first is not None for x in d_live[i]):
                continue
            if ("read", i) in clocks and not (cache and cache.prefetch):
                continue
            for rank in range(p.plan.ep):
                retained = [x for x in live if x.pr == rank]
                if service and not service.available("P", i, j, retained, rank):
                    continue
                prompts = [x for x in retained if x.first is None]
                if (len(prompts) < min(p.plan.batch, budget)
                        and len(retained) < source_slots):
                    senders.append((i, rank, prompts, len(retained)))
        if not senders:
            return None
        if unified or j.req.output == 1:
            receivers.append((-1, 0, []))
        else:
            for k, live in enumerate(d_live):
                for rank in range(d.plan.ep):
                    reserved = [x for x in live if x.dr == rank]
                    if service and not service.available("D", k, j, reserved, rank):
                        continue
                    if len(reserved) < slots:
                        receivers.append((k, rank, reserved))
        if not receivers:
            return None

        def score(pair):
            (i, pr, prompts, held), (k, dr, reserved) = pair
            base = (len(prompts), held, len(p_live[i]), len(reserved),
                    len(d_live[k]) if k >= 0 else 0, ("write", k) in clocks, i, pr, k, dr)
            if cfg.route_policy == "cache_aware":
                if fabric:
                    hits, ready = store.lookup(j.req, (i, pr), now, j.arrival)
                else:
                    hits, ready = store.lookup(j.req, (i, pr), now)
                return (-len(hits), ready, *base)
            if cfg.route_policy == "round_robin":
                return ((i*p.plan.ep+pr-admissions) % (np*p.plan.ep),
                        (k*d.plan.ep+dr-admissions) % (nd*d.plan.ep), *base)
            if cfg.route_policy == "least_loaded" or k < 0:
                return base
            first, step = solo(j.req.prompt,j.req.id)
            queued_p = sum(solo(x.req.prompt,x.req.id)[0]*(1-x.history/x.req.prompt) for x in p_live[i]
                           if x.first is None)
            queued_d = sum(solo(x.req.prompt,x.req.id)[1]*max(0, (x.req.predicted_output or x.req.output)-
                           max(1, x.generated)) for x in d_live[k])
            info = transfer(0, j.req.prompt, True, pr, dr, None)
            ahead = sum(f[1] for f in active if f[0].p == i or f[0].d == k)
            rate = min(cfg.bandwidth_gbs, cfg.send_gbs or inf, cfg.receive_gbs or inf)
            rate*=p.network_rate
            if net and info["bytes"]:
                from ifsim.distributed.pd_ports import add_ports
                bounds={}
                demand={}
                for route in info["flows"]:
                    portion=route["bytes"]/info["bytes"]
                    pd_path(route, info, i, k, demand, bounds)
                    add_ports(demand,bounds,p,"read",i,route["src"],portion)
                    add_ports(demand,bounds,d,"write",k,route["dst"]-info["target_offset"],portion)
                rate=min([rate]+[bounds[key]/fraction/1e6 for key,fraction in demand.items()])
            move = (info["bytes"]+ahead)/(rate*1e6)+info["startup_ms"]
            if pooled and i == k:
                move = 0
            tail = step*((j.req.predicted_output or j.req.output)-1)
            return (max(first+queued_p+move, queued_d)+tail, queued_d, *base)

        pairs = product(senders, receivers)
        if pooled and j.req.output > 1:
            pairs = ((a,b) for a,b in pairs if service.pair(a[:2], b[:2]))
        best = min(pairs, key=score, default=None)
        if best is None:
            return None
        (i, pr, _, _), (k, dr, _) = best
        if unified and j.req.output > 1:
            return i, pr, i, pr
        return i, pr, k, dr

    def release(j):
        if j.first is not None and not j.pending:
            if not (fabric and j in store.held):
                if j.write_end > now+EPS:
                    push(j.write_end, "unpin", j)
                else:
                    p_live[j.p].remove(j)
            if store and not (unified or j.local):
                for e in j.pinned:
                    e.pins -= 1
            j.ready = now
            if getattr(j,"drain_client",False):
                complete(j)

    def finish(j):
        if spec:
            spec.release(j)
        if store and (unified or j.local):
            for e in j.pinned:
                e.pins -= 1
        if j.d >= 0 and not (fabric and j in store.returning):
            d_live[j.d].remove(j)
        if not client:
            complete(j)

    def complete(j):
        r = j.req
        if cfg.trace:
            for k in graph.edges[r.id]:
                if graph.nodes[k].tool_delays:
                    push(now+graph.delays[r.id,k], "tool_return", (r.id,k,now))
                for name, attempts in graph.tool_info.get(k, {}).get("attempts", {}).items():
                    for index, attempt in enumerate(attempts):
                        timeline.append(dict(kind="tool_attempt", id=k, parent_id=r.id, tool=name,
                                             attempt=index+1, status=attempt["status"], cost=attempt["cost"],
                                             start_ms=now+attempt["start_ms"], end_ms=now+attempt["end_ms"]))
        for child, arrival in graph.complete(r.id, now):
            successor = Job(child, arrival)
            if fabric and ((arrival > now and cache.prefetch_policy == "future") or
                           (child.think_ms > 0 and cache.prefetch_policy == "online")):
                store.prefetch_turn(successor, now, r)
            push(arrival, "arrival", successor)
        reports.append(dict(id=r.id, arrival_ms=j.arrival, p=j.p, d=j.d, pr=j.pr, dr=j.dr, queue_ms=j.start-j.arrival,
                            **(dict(cache_hit_tokens=j.hit, computed_prompt=r.prompt-j.hit,
                                    cache_tiers=dict(j.hit_tiers), cache_ready_ms=j.cache_ready,
                                    cache_fetch_ms=j.cache_ready-j.start) if store else {}),
                            **(dict(cache_decision=store.decisions[r.id], parent_id=r.parent_id,
                                    prompt_tokens=r.prompt) if fabric else {}),
                            ttft_ms=j.first-j.arrival, first_ms=j.first, kv_ready_ms=j.ready,
                            transfer_tail_ms=j.ready-j.first, payload_bytes=j.payload,
                            overlap_ms=j.overlap, decode_wait_ms=j.decode_wait,
                            token_ms=j.token_ms, first_gap_ms=j.first_gap, end_ms=now,
                            latency_ms=now-j.arrival, max_gap_ms=j.worst if r.output > 1 else None,
                            tpot_ms=(now-j.first)/(r.output-1) if r.output > 1 else None))
        if current():
            reports[-1].update(output=r.output, prompt=r.prompt)
        if client:
            client.report(j, reports[-1])
        pending_nodes[owners[r.id]] -= 1
        if service and not pending_nodes[owners[r.id]]:
            service.done(owners[r.id])
        if cfg.concurrency or (agent_slots and not pending_nodes[owners[r.id]]):
            req = next(clients, None)
            if req:
                push(now, "arrival", Job(req, now))

    def start_flow(j, info, end_token, layer):
        demand = {"fabric": 1.}
        for key, rate in ((("tx", j.p), cfg.send_gbs), (("rx", j.d), cfg.receive_gbs)):
            if rate:
                capacities[key] = rate*1e6*p.network_rate
                demand[key] = 1.
        for route in info["flows"]:
            pd_path(route, info, j.p, j.d, demand, capacities)
            if fabric:
                fabric.connect(demand, ("read", j.p, route["src"]),
                               ("write", j.d, route["dst"]-info["target_offset"]),
                               route["bytes"]/info["bytes"])
            for key, dev in ((("read", j.p, route["src"]), src),
                             (("write", j.d, route["dst"]-info["target_offset"]), device)):
                if pooled:
                    key = ('read', *key[1:])
                unit=p if key[0]=="read" else d
                portion=route["bytes"]/info["bytes"]
                if net:
                    from ifsim.distributed.pd_ports import add_ports
                    add_ports(demand,capacities,unit,*key,portion)
                capacities[key] = unit.hbm_gbs*1e6
                demand[key] = demand.get(key, 0.)+portion
        active.append([j, info["bytes"], demand, end_token, layer])

    while service is not None or len(reports) < len(trace) or (fabric and fabric.tasks):
        if service:
            service.now = now
        if fabric:
            store.settle(now, p_live, d_live)
        # Settle simultaneous completions before assigning newly released slots.
        while events and events[0][0] <= now+EPS:
            _, _, kind, data = heappop(events)
            if kind == "arrival" and client:
                client.admit(data, now)
            elif kind == "client_free":
                client.next(data, now)
            elif kind == "client_token":
                job, index = data
                if service and service.cfg.warmup_ms <= now < service.cfg.horizon:
                    service.emitted += 1
                if index == job.req.output:
                    if job.pending:
                        job.drain_client = True
                    else:
                        complete(job)
            elif kind in ("arrival", "client_ready"):
                if service and not data.req.parents:
                    service.arrive(data)
                else:
                    waiting.append(data)
            elif kind == "tool_return":
                parent, child, start = data
                timeline.append(dict(kind=kind, id=child, parent_id=parent, start_ms=start, end_ms=now))
            elif kind == "unpin":
                p_live[data.p].remove(data)
            elif kind == "network":
                start_flow(*data)
            elif kind == "proposal":
                spec.start(data,now)
        for key, clock in list(clocks.items()):
            while clock.layers and clock.progress+EPS >= clock.layers[-1][1]:
                layer, _ = clock.layers.pop()
                for j, lane in zip(clock.jobs, clock.lanes):
                    send(j, lane, layer)
            if clock.progress+EPS < clock.duration:
                continue
            del clocks[key]
            clock.event.update(end_ms=now, hbm_stall_ms=clock.delay)
            if fences:
                fences.complete(clock.event["physical_start"],clock.event["integrated_memory"],now)
            if clock.event["kind"] != "decode":
                pre_ms += now-clock.event["start_ms"]
            else:
                dec_ms += now-clock.event["start_ms"]
            if service:
                service.rounds += 1
            for j, lane in zip(clock.jobs, clock.lanes):
                emitted = 1
                if spec and lane.emit:
                    abort = (client is not None and client.cfg.cancel_after_ms is not None and
                             now > j.arrival + client.cfg.cancel_after_ms)
                    emitted = spec.commit(j,clock,now,abort)
                if service:
                    for _ in range(emitted):
                        service.tokens(now,lane,delivered=client is None)
                if client and lane.emit:
                    client.expire(j,now,j.generated+emitted)
                    if not emitted:
                        finish(j)
                        if client.close(j,now):
                            complete(j)
                        continue
                if not lane.decode:
                    if not cfg.layerwise:
                        send(j, lane, None)
                    j.history += lane.query
                    if store:
                        store.publish(j, now, clock.duration*store.width/clock.event["tokens"])
                    if lane.emit:
                        j.first = j.last = now
                        j.token_ms = [now]
                        j.generated = 1
                        if client:
                            client.emit(j, now)
                        release(j)
                        if j.req.output == 1:
                            finish(j)
                else:
                    j.token_ms.extend([now]*emitted)
                    gap = now-j.last
                    if j.generated == 1:
                        j.first_gap = gap
                    j.worst = max(j.worst, gap)
                    j.generated += emitted
                    if fabric and j.req.generated_ids:
                        j.history = j.req.prompt+j.generated-1
                        store.publish(j, now, clock.duration*store.width/clock.event["tokens"], decoded=True)
                    j.last = now
                    if client:
                        client.emit(j, now)
                    if j.generated == j.req.output:
                        finish(j)
        if events and events[0][0] <= now+EPS:
            continue
        if service:
            service.solo = solo
            service.update(waiting, len(reports))
            if getattr(service,"chunk",None) and service.chunk != cap:
                cap = store.cap = service.chunk
                store.suffix.cache_clear()
                solo.cache_clear()
            if service.finished and not fabric.tasks:
                break
        if fabric and cache.prefetch_policy in ("slack", "future","online") and len(waiting) > 1:
            waiting = deque(sorted(waiting, key=lambda x: x.arrival+min(
                x.req.ttft_budget_ms or inf, target_ttft_ms or inf)-store.suffix(x.req.prompt, 0, len(store.paths[x.req.id]) * store.width)))
        while waiting or (service and service.queued()):
            if service:
                j,choice=service.select(waiting,route)
                if choice is None:
                    break
            else:
                choice = route(waiting[0])
                if choice is None:
                    break
                j = waiting.popleft()
            j.p, j.pr, j.d, j.dr = choice
            j.local = pooled and service.hybrid(j.p)
            j.start = now
            admissions += 1
            if store:
                store.admit(j, now)
                if not fabric and j.cache_ready > now+EPS:
                    push(j.cache_ready, "cache_ready", j)
            p_live[j.p].append(j)
            if j.d >= 0:
                d_live[j.d].append(j)

        for i, live in enumerate(p_live):
            if ("read", i) in clocks or (unified and ("write", i) in clocks):
                continue
            if store and not cache.prefetch and any(j.cache_ready > now+EPS for j in live):
                continue
            batch, lanes = [], []
            for rank in range(p.plan.ep):
                prompts = [j for j in live if j.pr == rank and j.first is None and j.cache_ready <= now+EPS]
                prompts=prompts[:limit(i,True)]
                remaining = budget
                if pooled and service.hybrid(i):
                    decoders = d_live[i]
                    if spec:
                        decoders = spec.issue([q for q in decoders if q.dr == rank and q.ready is not None
                                               and q.generated < q.req.output
                                               and (not client or client.credit(q,now))], i, now)
                    for job in decoders:
                        if job.dr != rank or job.ready is None or job.generated >= job.req.output or (client and not client.credit(job,now)):
                            continue
                        if job.generated == 1:
                            job.decode_wait = now-job.ready
                        batch.append(job)
                        lanes.append(Lane(job.req.id, job.req.prompt+job.generated-1, 1, True, True, 0))
                        remaining -= 1
                for n, j in enumerate(prompts):
                    q = min(cap, j.req.prompt-j.history, remaining//(len(prompts)-n))
                    if store and any(store.limit) and has_state and j.history < len(store.paths[j.req.id])*store.width:
                        q = min(q, store.width-j.history % store.width)
                    remaining -= q
                    batch.append(j)
                    lanes.append(Lane(j.req.id, j.history, q, False, j.history+q == j.req.prompt, 0))
            if batch:
                max_p_batch = max(max_p_batch, len(batch))
                launch(p, i, batch, lanes, True)
        for k, live in enumerate(d_live):
            if pooled and service.hybrid(k):
                continue
            if ("write", k) in clocks or (unified and (("read", k) in clocks or any(
                    x.first is None for x in p_live[k]))):
                continue
            batch = [j for j in live if j.ready is not None and j.generated < j.req.output
                     and (not client or client.credit(j,now))
                     and not (service and j in service.moving)]
            batch=batch[:limit(k,False)]
            if spec and batch:
                batch = spec.issue(batch,k,now)
            if batch:
                for job in batch:
                    if job.generated == 1:
                        job.decode_wait = now-job.ready
                lanes = [Lane(j.req.id, j.req.prompt+j.generated-1, 1, True, True, 0) for j in batch]
                launch(d, k, batch, lanes, False)

        if not service and len(reports) == len(trace) and not (fabric and fabric.tasks):
            break
        copies, startup = fabric.dispatch(now) if fabric else ([], inf)
        flows = active+[t.flow for t in copies]+(spec.transfers if spec else [])
        limited,limits,edge=flows,capacities,inf
        if windows:
            from .pd_resources import ceilings
            limited,limits,edge=ceilings(capacities,flows,windows,now,0 if unified or pooled else p_cards,p,d)
        rates, samples = arbitrate(clocks, limited, limits, share, fair_rates, cfg.trace or bool(fabric), unified or pooled)
        spans = [x[1]/rate if rate else inf for x, rate in zip(flows, rates)]
        if windows or leases_cfg:
            from .pd_resources import external
            edge=min(edge,external(clocks,windows,now))
        boundary = min(((c.limit-c.progress)/c.speed for c in clocks.values() if c.speed), default=edge)
        boundary=min(boundary,edge)
        dt = min(startup, boundary, min(spans, default=inf), events[0][0]-now if events else inf)
        if service:
            dt=min(dt,service.next_event()-now)
            service.advance(dt)
        if not isfinite(dt) or dt < -EPS:
            raise RuntimeError("PD simulation stalled")
        if meter:
            meter.tick(now,dt,clocks,flows)
        if store:
            for side, i in clocks:
                if side == "read":
                    for j in p_live[i]:
                        if j.cache_ready > now+EPS:
                            store.stats["overlap_request_ms"] += dt
        if net and net.paths:
            for flow, rate in zip(flows, rates):
                for key, amount in flow[2].items():
                    if isinstance(key, str) and key.startswith("path/"):
                        switch_bytes[key] += amount * rate * dt
            for clock in clocks.values():
                for key, rate in clock.keys:
                    if isinstance(key, str) and key.startswith("path/"):
                        switch_bytes[key] += clock.speed * rate * dt
        for clock in clocks.values():
            clock.advance(dt)
        if fabric:
            fabric.advance(copies, flows, rates, now, dt, samples)
        if spec and spec.transfers:
            spec.advance(rates[len(active)+len(copies):],dt,now+dt)
        if active:
            peak_flows = max(peak_flows, len(active))
            network_ms += dt
            if len(active) > 1:
                contested_ms += dt
            for j in {x[0] for x in active if x[0].first is None}:
                j.overlap += dt
            if cfg.trace:
                timeline.append(dict(kind="network", start_ms=now, end_ms=now+dt,
                                     ids=[x[0].req.id for x in active], end_tokens=[x[3] for x in active],
                                     layers=[x[4] for x in active], hbm=samples, rates_gbs=[v/1e6 for v in rates[:len(active)]]))
        now += dt
        for i in reversed(range(len(active))):
            if spans[i] <= dt+EPS:
                j = active.pop(i)[0]
                j.pending -= 1
                release(j)
            else:
                active[i][1] -= rates[i]*dt

    if service:
        stats = service.result(reports, target_ttft_ms, target_tpot_ms, total_bytes)
        if switch_bytes:
            stats["path_bytes"] = dict(switch_bytes)
        if meter:
            stats["gpu_meter"] = meter.report(now)
        if spec:
            stats["speculation"] = spec.report(p_cards+d_cards)
            stats["draft_cards"] = draft_cards
        return stats
    completed = max(x["end_ms"] for x in reports)
    elapsed = completed-min(r.arrival_ms for r in roots)
    metrics = {key: distribution(r[key] for r in reports) for key in
               ("ttft_ms", "tpot_ms", "first_gap_ms", "max_gap_ms", "queue_ms",
                "latency_ms", "transfer_tail_ms", "decode_wait_ms")}
    metrics.update(prefill_peak_bytes=p.peak, decode_peak_bytes=d.peak, payload_bytes=total_bytes,
                   prefill_utilization=p.busy/(np*elapsed), decode_utilization=d.busy/(nd*elapsed),
                   network_ms=network_ms, concurrent_ms=contested_ms, peak_flows=peak_flows,
                   fabric_utilization=total_bytes/(elapsed*capacities["fabric"]),
                   overlap_request_ms=sum(r["overlap_ms"] for r in reports),
                   prefill_cards=p_cards, decode_cards=d_cards, hourly_cost=hourly,
                   run_cost=hourly*elapsed/3.6e6, max_prefill_batch=max_p_batch,
                   prefill_stalls_ms=dict(p.stalls), decode_stalls_ms=dict(d.stalls),
                   hbm_stall_ms=sum(p.stalls.values())+sum(d.stalls.values()),
                   decode_device=asdict(device))

    if meter:
        metrics["gpu_meter"] = meter.report(now)
    if spec:
        metrics["speculation"] = spec.report(p_cards+d_cards)
        metrics["draft_cards"] = draft_cards
    if current():
        metrics["integrated"]=current().describe()
        units=[p] if unified else [p,d]
        metrics["port_stall_ms"]=sum(sum(u.port_stalls.values()) for u in units)
        metrics["hbm_stall_ms"]=max(0,sum(sum(u.stalls.values()) for u in units)-metrics["port_stall_ms"])
        if switch_bytes:
            from ifsim.planner.pricing import applied
            applied("paths")
            metrics["path_bytes"] = dict(switch_bytes)
        metrics["fabric_gbs"]=capacities["fabric"]/1e6
        metrics["dma_share"]=share
        metrics["pd_ports_gbs"]={str(key):v/1e6 for key,v in capacities.items()
                                  if isinstance(key,tuple) and key[0]=="pd_port"}
    if store:
        metrics["prefix_cache"] = store.report()
        metrics["unified"] = unified
        if fabric:
            metrics["prefix_cache"]["drain_ms"] = now-completed
            metrics["dependent_turns"] = len(trace)-len(roots)
        if unified:
            metrics.update(prefill_utilization=pre_ms/(np*elapsed), decode_utilization=dec_ms/(np*elapsed))

    deadlines = {r.id: min(r.ttft_budget_ms or inf, target_ttft_ms or inf) for r in trace}
    if fabric:
        for report in reports:
            limit = deadlines[report["id"]]
            report["ttft_budget_ms"] = None if limit == inf else limit
            report["ttft_slack_ms"] = None if limit == inf else limit-report["ttft_ms"]

    def deadline(key, target):
        misses = [r["id"] for r in reports if r[key] is not None
                  and r[key] > (deadlines[r["id"]] if key=="ttft_ms" else target or inf)+EPS]
        return dict(met=not misses, target_ms=target, missed_ids=misses)

    tt = deadline("ttft_ms", target_ttft_ms)
    tp = deadline("max_gap_ms", target_tpot_ms)
    cancelled = {r["id"] for r in reports if r.get("cancelled")}
    if cancelled:
        original = {r.id:r.output for r in trace}
        for row in reports:
            row["truncated_tokens"] = original[row["id"]] - len(row["token_ms"])
            if fabric:
                row["output_truncated_tokens"] = row["truncated_tokens"]
    joint = sorted(set(tt["missed_ids"]+tp["missed_ids"]) | cancelled)
    missed = set(joint)
    good = sum(r.output for r in trace if r.id not in missed)
    if fabric:
        metrics.update(graph.summarize(reports, missed, elapsed, metrics["run_cost"]))
    metrics["goodput_tps"] = good*1000/elapsed
    metrics["good_tokens"] = good
    metrics["source_slots"] = source_slots
    metrics["cost_per_million_good_tokens"] = hourly*elapsed/3.6/good if good else None
    return PDResult(plan, cfg, p_cards+d_cards+draft_cards, elapsed,
                    sum(r.prompt for r in trace)*1000/elapsed, sum(len(r["token_ms"]) for r in reports)*1000/elapsed,
                    len(trace)*1000/elapsed, metrics["ttft_ms"]["mean"],
                    metrics["tpot_ms"]["mean"] if metrics["tpot_ms"] else None,
                    max(p.peak, d.peak, spec.proposer.memory if draft_cards else 0), metrics, reports, timeline, tt, tp,
                    dict(met=not joint, missed_ids=joint, goodput_rps=(len(trace)-len(joint))*1000/elapsed))


def search_pd(model, cards, pd, batches, pd_concurrencies, kwargs, objective,
              max_ttft_ms, max_tpot_ms, tp_sizes, pp_sizes, cp_sizes, pcp_sizes,
              dcp_sizes, chunk_sizes, kv_split_sizes, dsa_fusion_sizes, dsa_fusion_modes,
              dp_sizes, ep_sizes, pd_prefill_plans, pd_routings, prefix_cache=None, **other):
    from ifsim.planner import predict
    unified = pd is None
    if unified and (pd_prefill_plans or pd_concurrencies):
        raise ValueError("PD prefill plans and concurrency require split pools")
    if unified and dp_sizes is None:
        dp_sizes = [n for n in range(1, cards+1) if cards % n == 0]
    cfg = PDConfig(route_policy=prefix_cache.route_policy) if unified else (
        PDConfig(**pd) if isinstance(pd, dict) else pd)
    if not isinstance(cfg, PDConfig):
        raise ValueError("expected PDConfig or dict")
    unsupported = [key for key, value in other.items() if value is not None]
    if unsupported:
        raise ValueError("unsupported PD search axes: "+", ".join(unsupported))
    args = dict(kwargs)
    for name, limit in (("target_ttft_ms", max_ttft_ms), ("target_tpot_ms", max_tpot_ms)):
        if args.get(name) is not None:
            positive(target=args[name])
        if limit is not None:
            positive(limit=limit)
            args[name] = min(args.get(name) or inf, limit)
    axes = []
    for values in (tp_sizes, pp_sizes, dp_sizes, ep_sizes, cp_sizes, pcp_sizes, dcp_sizes, batches):
        if values is None:
            values = [1]
        if not values:
            raise ValueError("empty PD plan axis")
        for x in values:
            dimensions(size=x)
        axes.append(sorted(set(values)))
    if pd_concurrencies is not None and (not pd_concurrencies or cfg.concurrency is not None):
        raise ValueError("use either a fixed concurrency or a nonempty sweep")
    axes.append(list(dict.fromkeys(pd_concurrencies or [cfg.concurrency])))
    knobs = dict(prefill_chunk_size=chunk_sizes, kv_splits=kv_split_sizes,
                 dsa_fusion=dsa_fusion_sizes, dsa_fusion_mode=dsa_fusion_modes)
    varying = {}
    for key, values in knobs.items():
        if values is not None:
            if not values or args.get(key) is not None:
                raise ValueError("provide fixed or nonempty sweep for "+key)
            varying[key] = list(dict.fromkeys(values))
    if pd_prefill_plans is not None and not pd_prefill_plans:
        raise ValueError("empty prefill plans")
    if pd_routings is not None and not pd_routings:
        raise ValueError("empty routing candidates")
    plans = [Plan(**v) if isinstance(v, dict) else v for v in (pd_prefill_plans or [cfg.prefill_plan])]
    if not all(isinstance(v, Plan) for v in plans):
        raise ValueError("expected prefill Plans")
    axes.append(list(dict.fromkeys(plans)))
    axes.append(list(dict.fromkeys(pd_routings or [cfg.route_policy])))
    rows = []
    for tp, pp, dp, ep, cp, pcp, dcp, batch, concurrency, source, policy in product(*axes):
        target = Plan(tp, pp, dp, ep, batch, cp, pcp, dcp)
        if unified and target.cards != cards:
            continue
        for np in ([0] if unified else range(1, cards//source.cards+1)):
            nd, rem = divmod(cards-np*source.cards, target.cards)
            if nd < 1 or (rem and not cfg.allow_unused):
                continue
            for workers, combo in product(range(1 if cfg.allow_unused else nd, nd+1),
                                          product(*varying.values())):
                config = None if unified else replace(cfg, prefill_plan=source, route_policy=policy,
                                                      prefill_instances=np, decode_instances=workers,
                                                      concurrency=concurrency)
                try:
                    opts = dict(args, **dict(zip(varying, combo)))
                    cache = replace(prefix_cache, route_policy=policy) if unified else prefix_cache
                    r = predict(model, target, pd=config, prefix_cache=cache, **opts)
                except Incompatible:
                    continue
                if (r.metrics.get("monte_carlo", r.metrics)["good_tasks"] > 0 if objective.startswith("task_") else
                        r.joint_slo["met"] or (objective == "goodput" and r.metrics["goodput_tps"] > 0)):
                    r.metrics["search_options"] = dict(zip(varying, combo))
                    rows.append(r)
    if objective == "goodput":
        return sorted(rows, key=lambda r: (-r.metrics["goodput_tps"], r.metrics["hourly_cost"],
                                            r.cards, r.ttft_ms))
    if objective == "latency":
        return sorted(rows, key=lambda r: (r.metrics["latency_ms"]["mean"], -r.output_tps))
    return sorted(rows, key=lambda r: (-r.output_tps, r.ttft_ms))

# Stable legacy import paths for annotations and pickles.
PDConfig.__module__ = "ifsim.pd"
