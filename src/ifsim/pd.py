"""Event-driven heterogeneous prefill/decode deployment on two GPU pools."""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from heapq import heappop, heappush
from itertools import count, product
from math import ceil, inf, isfinite

from .config import DEVICES, Device, Plan
from .continuous import Lane, Request, distribution
from .core import dimensions, positive
from .cuda import CudaConfig, price_round
from .graph_pool import GraphPool
from .reshard import reshard_kv
from .schedule import Incompatible
from .theory import Topology

ROUND_ENGINE = object()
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
    source_slots: int = 2
    request_count: int = 1
    concurrency: int | None = None
    prefill_topology: Topology | None = None
    prefill_profile: dict | None = None
    prefill_card_limit: int | None = None
    decode_card_limit: int | None = None
    trace: bool = False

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
                   request_count=self.request_count, source_slots=self.source_slots)
        for key in ("concurrency", "prefill_card_limit", "decode_card_limit"):
            if getattr(self, key) is not None:
                dimensions(**{key: getattr(self, key)})
        for rate in (self.bandwidth_gbs, self.send_gbs, self.receive_gbs):
            if rate is not None:
                positive(bandwidth=rate)
        if self.bandwidth_gbs is None or not 0 <= self.startup_us < inf:
            raise ValueError("invalid PD network parameters")
        if type(self.pipeline) is not bool or type(self.trace) is not bool:
            raise ValueError("pipeline and trace must be boolean")
        if self.prefill_plan.batch != 1 or self.prefill_plan.dp != 1 or self.prefill_plan.ep != 1:
            raise ValueError("one P instance consumes one prompt at a time with DP=EP=1")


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
    decode_wait: float | None = None
    payload: int = 0
    overlap: float = 0.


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
    def __init__(self, model, plan, options, device, topology):
        from .planner import predict
        self.plan = plan
        self.device = device
        self.cuda = options.get("cuda")
        if isinstance(self.cuda, dict):
            self.cuda = CudaConfig(**self.cuda)
        self.graphs = defaultdict(set)
        self.pools = defaultdict(lambda: GraphPool(self.cuda, plan.pp, 1, device.gib*2**30))
        self.steps = defaultdict(int)
        self.peak = 0
        self.busy = 0.
        self.algorithm = options.get("cp_algorithm", "ring")
        self.evaluate = predict(model, plan, device=device, topology=topology,
                                requests=ROUND_ENGINE, **options)
        # Identical lane shapes share numerical costs, never live CUDA or routing state.
        self.cached = None
        if not self.cuda and not options.get("moe") and not options.get("kernel_details"):
            @lru_cache(maxsize=4096)
            def cached(shapes, pages, paused):
                group = [Lane(str(i), *shape, 0) for i, shape in enumerate(shapes)]
                bill = self.evaluate([(group, pages, paused)], 1, self.algorithm)
                if bill is None:
                    return None
                return {k: bill[k] for k in ("ms", "peak_bytes", "tokens", "ops_ms")}
            self.cached = cached

    def price(self, worker, lanes, pages, paused):
        parts = [(lanes, pages, paused)]
        self.steps[worker] += 1
        if self.cached:
            cost = self.cached(tuple((x.history, x.query, x.decode, x.emit) for x in lanes), pages, paused)
        else:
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
        self.peak = max(self.peak, cost["peak_bytes"])
        self.busy += cost["ms"]
        return cost


def run_pd(model, plan, pd, device, topology, prompt, output, requests,
           target_ttft_ms, target_tpot_ms, prefill_chunk_size, max_num_batched_tokens,
           sliding_window, **options):
    cfg = PDConfig(**pd) if isinstance(pd, dict) else pd
    if not isinstance(cfg, PDConfig):
        raise ValueError("expected PDConfig or dict")
    if plan.dp != 1 or plan.ep != 1:
        raise Incompatible("use instance counts instead of DP/EP inside PD workers")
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
    if not trace or len({r.id for r in trace}) != len(trace):
        raise ValueError("expected nonempty trace with unique IDs")
    if any(r.prompt+r.output > model.context for r in trace):
        raise Incompatible("PD request exceeds model context")
    if options.get("kernel_details") and not cfg.trace:
        raise ValueError("PD kernel details require trace=true")
    if cfg.concurrency and cfg.concurrency > len(trace):
        raise ValueError("concurrency exceeds request_count")
    p_plan = cfg.prefill_plan
    np, nd = cfg.prefill_instances, cfg.decode_instances
    if ((cfg.prefill_card_limit and np*p_plan.cards > cfg.prefill_card_limit) or
            (cfg.decode_card_limit and nd*plan.cards > cfg.decode_card_limit)):
        raise Incompatible("PD instance count exceeds inventory")
    src = DEVICES[cfg.prefill_device] if isinstance(cfg.prefill_device, str) else cfg.prefill_device
    p_opts = dict(options, execution_profile=cfg.prefill_profile)
    p = Compute(model, p_plan, p_opts, src, cfg.prefill_topology)
    d = Compute(model, plan, options, device, topology)
    block = options.get("block", 1)
    budget = max_num_batched_tokens or model.context
    cap = min(prefill_chunk_size or model.context, budget)
    slots = min(plan.batch, budget)
    window = model.window or model.context

    @lru_cache(maxsize=1024)
    def transfer(start, end, final):
        return reshard_kv(model, p_plan, plan, end, row_start=start, include_state=final,
                          kv_dtype=options.get("kv_dtype", "bf16"), kv_group_size=options.get("kv_group_size"),
                          device=src, block=block, startup_us=cfg.startup_us, routes=[(0, 0, 1)])

    # A flow is one request chunk, split across its physical endpoints.
    capacities = {"fabric": cfg.bandwidth_gbs*1e6}
    active = []
    timeline, reports = [], []
    events, serial = [], count()
    waiting = deque()
    p_live, d_live = [[] for _ in range(np)], [[] for _ in range(nd)]
    p_busy, d_busy = [False]*np, [False]*nd
    now = 0.
    peak_flows = total_bytes = 0
    network_ms = contested_ms = 0.

    def push(at, kind, data):
        heappush(events, (at, next(serial), kind, data))

    clients = iter(trace)
    for _ in range(cfg.concurrency or len(trace)):
        req = next(clients)
        push(req.arrival_ms, "arrival", Job(req, req.arrival_ms))

    def pages(jobs, layout, prefill):
        return sum(ceil(min(window, j.req.prompt+(0 if prefill else j.req.output-1))/
                        (block*layout.kv_ranks)) for j in jobs)

    def compute(unit, worker, jobs, lanes, live, prefill):
        reserved = pages(live, unit.plan, prefill)
        bill = unit.price(worker, lanes, reserved, len(live)-len(lanes))
        end = now+bill["ms"]
        if cfg.trace:
            timeline.append(dict(kind="prefill" if prefill else "decode", worker=worker,
                                 start_ms=now, end_ms=end, ids=[j.req.id for j in jobs],
                                 tokens=bill["tokens"], reserved_pages=reserved, ops_ms=bill["ops_ms"],
                                 kernels=bill.get("kernels"), cuda=bill.get("cuda")))
        return end

    def launch_p(j):
        q = min(cap, j.req.prompt-j.history)
        lane = Lane(j.req.id, j.history, q, False, j.history+q == j.req.prompt, 0)
        end = compute(p, j.p, [j], [lane], p_live[j.p], True)
        push(end, "chunk", (j, q))

    def release(j):
        if j.first is not None and not j.pending:
            p_live[j.p].remove(j)
            j.ready = now

    def finish(j):
        r = j.req
        reports.append(dict(id=r.id, arrival_ms=j.arrival, p=j.p, d=j.d, queue_ms=j.start-j.arrival,
                            ttft_ms=j.first-j.arrival, first_ms=j.first, kv_ready_ms=j.ready,
                            transfer_tail_ms=j.ready-j.first, payload_bytes=j.payload,
                            overlap_ms=j.overlap, decode_wait_ms=j.decode_wait,
                            first_gap_ms=j.first_gap, end_ms=now,
                            latency_ms=now-j.arrival, max_gap_ms=j.worst if r.output > 1 else None,
                            tpot_ms=(now-j.first)/(r.output-1) if r.output > 1 else None))
        if j.d >= 0:
            d_live[j.d].remove(j)
        if cfg.concurrency:
            req = next(clients, None)
            if req:
                push(now, "arrival", Job(req, now))

    def start_flow(j, info, end_token):
        demand = {"fabric": 1.}
        for key, rate in ((("tx", j.p), cfg.send_gbs), (("rx", j.d), cfg.receive_gbs)):
            if rate:
                capacities[key] = rate*1e6
                demand[key] = 1.
        for route in info["flows"]:
            for key, dev in ((("read", j.p, route["src"]), src),
                             (("write", j.d, route["dst"]), device)):
                capacities[key] = dev.bandwidth*1e6
                demand[key] = demand.get(key, 0.)+route["bytes"]/info["bytes"]
        active.append([j, info["bytes"], demand, end_token])

    while len(reports) < len(trace):
        # Settle simultaneous completions before assigning newly released slots.
        while events and events[0][0] <= now+EPS:
            _, _, kind, data = heappop(events)
            if kind == "arrival":
                waiting.append(data)
            elif kind == "network":
                start_flow(*data)
            elif kind == "chunk":
                j, q = data
                start = j.history
                j.history += q
                final = j.history == j.req.prompt
                if final:
                    p_busy[j.p] = False
                    j.first = j.last = now
                    j.generated = 1
                if j.req.output == 1:
                    if final:
                        release(j)
                        finish(j)
                    else:
                        launch_p(j)
                    continue
                if cfg.pipeline or final:
                    lo = max(start if cfg.pipeline else 0, j.req.prompt-window)
                    if lo < j.history:
                        info = transfer(lo, j.history, final)
                        if info["bytes"]:
                            j.pending += 1
                            j.payload += info["bytes"]
                            total_bytes += info["bytes"]
                            push(now+info["startup_ms"], "network", (j, info, j.history))
                            if cfg.trace:
                                timeline.append(dict(kind="send", id=j.req.id, p=j.p, d=j.d,
                                                     start_ms=now, payload_start_ms=now+info["startup_ms"],
                                                     start_token=lo, end_token=j.history, bytes=info["bytes"]))
                if final:
                    release(j)
                else:
                    launch_p(j)
            else:
                worker, batch = data
                d_busy[worker] = False
                for j in batch:
                    gap = now-j.last
                    if j.generated == 1:
                        j.first_gap = gap
                    j.worst = max(j.worst, gap)
                    j.generated += 1
                    j.last = now
                    if j.generated == j.req.output:
                        finish(j)

        while waiting:
            i = min((x for x in range(np) if not p_busy[x] and len(p_live[x]) < cfg.source_slots),
                    key=lambda x: len(p_live[x]), default=None)
            if i is None:
                break
            k = -1
            if waiting[0].req.output > 1:
                k = min(range(nd), key=lambda x: (len(d_live[x]), d_busy[x]))
                if len(d_live[k]) >= slots:
                    break
            j = waiting.popleft()
            j.p, j.d, j.start = i, k, now
            p_live[i].append(j)
            p_busy[i] = True
            if k >= 0:
                d_live[k].append(j)
            launch_p(j)

        for k in range(nd):
            if d_busy[k]:
                continue
            batch = [j for j in d_live[k] if j.ready is not None]
            if batch:
                for job in batch:
                    if job.generated == 1:
                        job.decode_wait = now-job.ready
                lanes = [Lane(j.req.id, j.req.prompt+j.generated-1, 1, True, True, 0) for j in batch]
                end = compute(d, k, batch, lanes, d_live[k], False)
                d_busy[k] = True
                push(end, "decode", (k, batch))

        if len(reports) == len(trace):
            break
        rates = fair_rates([x[2] for x in active], capacities)
        spans = [x[1]/rate for x, rate in zip(active, rates)]
        dt = min(min(spans, default=inf), events[0][0]-now if events else inf)
        if not isfinite(dt):
            raise RuntimeError("PD simulation stalled")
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
                                     rates_gbs=[v/1e6 for v in rates]))
        now += dt
        for i in reversed(range(len(active))):
            if spans[i] <= dt+EPS:
                j = active.pop(i)[0]
                j.pending -= 1
                release(j)
            else:
                active[i][1] -= rates[i]*dt

    elapsed = now-min(r.arrival_ms for r in trace)
    metrics = {key: distribution(r[key] for r in reports) for key in
               ("ttft_ms", "tpot_ms", "first_gap_ms", "max_gap_ms", "queue_ms",
                "latency_ms", "transfer_tail_ms", "decode_wait_ms")}
    metrics.update(prefill_peak_bytes=p.peak, decode_peak_bytes=d.peak, payload_bytes=total_bytes,
                   prefill_utilization=p.busy/(np*elapsed), decode_utilization=d.busy/(nd*elapsed),
                   network_ms=network_ms, concurrent_ms=contested_ms, peak_flows=peak_flows,
                   fabric_utilization=total_bytes/(elapsed*capacities["fabric"]),
                   overlap_request_ms=sum(r["overlap_ms"] for r in reports),
                   prefill_cards=np*p_plan.cards, decode_cards=nd*plan.cards,
                   decode_device=asdict(device))

    def deadline(key, target):
        misses = [r["id"] for r in reports if target is not None and r[key] is not None
                  and r[key] > target+EPS]
        return dict(met=not misses, target_ms=target, missed_ids=misses)

    tt = deadline("ttft_ms", target_ttft_ms)
    tp = deadline("max_gap_ms", target_tpot_ms)
    joint = sorted(set(tt["missed_ids"]+tp["missed_ids"]))
    return PDResult(plan, cfg, np*p_plan.cards+nd*plan.cards, elapsed,
                    sum(r.prompt for r in trace)*1000/elapsed, sum(r.output for r in trace)*1000/elapsed,
                    len(trace)*1000/elapsed, metrics["ttft_ms"]["mean"],
                    metrics["tpot_ms"]["mean"] if metrics["tpot_ms"] else None,
                    max(p.peak, d.peak), metrics, reports, timeline, tt, tp,
                    dict(met=not joint, missed_ids=joint, goodput_rps=(len(trace)-len(joint))*1000/elapsed))


def search_pd(model, cards, pd, batches, pd_concurrencies, kwargs, objective,
              max_ttft_ms, max_tpot_ms, tp_sizes, pp_sizes, cp_sizes, pcp_sizes,
              dcp_sizes, chunk_sizes, kv_split_sizes, dsa_fusion_sizes, dsa_fusion_modes, **other):
    from .planner import predict
    cfg = PDConfig(**pd) if isinstance(pd, dict) else pd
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
    for values in (tp_sizes, pp_sizes, cp_sizes, pcp_sizes, dcp_sizes, batches):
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
    rows = []
    for tp, pp, cp, pcp, dcp, batch, concurrency in product(*axes):
        target = Plan(tp=tp, pp=pp, cp=cp, pcp=pcp, dcp=dcp, batch=batch)
        for np in range(1, cards//cfg.prefill_plan.cards+1):
            nd, rem = divmod(cards-np*cfg.prefill_plan.cards, target.cards)
            if rem or nd < 1:
                continue
            config = replace(cfg, prefill_instances=np, decode_instances=nd, concurrency=concurrency)
            for combo in product(*varying.values()):
                try:
                    opts = dict(args, **dict(zip(varying, combo)))
                    r = predict(model, target, pd=config, **opts)
                except Incompatible:
                    continue
                if r.joint_slo["met"]:
                    r.metrics["search_options"] = dict(zip(varying, combo))
                    rows.append(r)
    if objective == "latency":
        return sorted(rows, key=lambda r: (r.metrics["latency_ms"]["mean"], -r.output_tps))
    return sorted(rows, key=lambda r: (-r.output_tps, r.ttft_ms))
