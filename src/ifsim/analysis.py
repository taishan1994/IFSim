"""Reports derived from the same local operation graph as the planner."""
from collections import Counter
from dataclasses import asdict, replace

from .blocks import layer, kv_heads
from .config import Plan, WIDTH, DEVICES
from .core import dimensions
from .planner import predict, Incompatible, GIB
from .theory import critical_rows, expert_coverage, overlap


def parameters(model):
    """Unique logical parameters represented by the graph, excluding TP replication."""
    m = model
    routed = sum(m.routed(i) for i in range(m.layers))
    groups = Counter(embedding=m.vocab*m.hidden, final_norm=m.hidden,
                     head=0 if m.tied else m.vocab*m.hidden)
    for is_moe, count in ((False, m.layers-routed), (True, routed)):
        if not count:
            continue
        for op in layer(m, Plan(), is_moe, 1, False, 2, 2):
            if op.weights:
                groups[("moe." if is_moe else "dense.")+op.name] += count*op.weights
    total = sum(groups.values())
    expert = 3*m.hidden*m.expert_dim*routed
    # Full vocabulary head is accessed even when the embedding table is tied.
    active = total - expert*(m.experts-m.top)
    if not m.tied:
        active -= (m.vocab-1)*m.hidden
    return dict(total=total, active_per_token=active, routed_layers=routed,
                routed_expert_weights=expert*m.experts, by_module=dict(groups))


def analyze(model, plan=Plan(), *, overlap_fraction=0, **options):
    """Single-plan accounting, thresholds and conditional estimates."""
    m, p = model, plan
    result = predict(m, p, **options)
    device = options.get("device", DEVICES["h100"])
    dtype = options.get("dtype", "bf16")
    w = WIDTH[dtype]
    kv = WIDTH[options.get("kv_dtype", "bf16")]
    hw = device.hardware(dtype)
    row = (m.latent+m.rope+m.index_dim if m.latent else 2*kv_heads(m, p)*m.dim)
    per_position = kv*row*m.layers*p.batch
    projected = m.heads//p.tp
    name = "q_up" if m.latent else "qkv"
    n = projected*(m.nope+m.rope) if m.latent else (projected+2*kv_heads(m, p))*m.dim
    k = (m.q_rank or m.hidden) if m.latent else m.hidden
    report = dict(prediction=asdict(result), parameters=parameters(m),
                  global_requests=p.requests, cards=p.cards, peak_gib=result.peak.total/GIB,
                  ridge_flop_per_byte=hw.tensor/hw.hbm,
                  projection=name, critical_projection_rows=critical_rows(n, k, hw, w),
                  kv_bytes_per_position=per_position,
                  resident_parameters_by_stage=[s.weights/w for s in result.stages])
    if m.experts:
        report["decode_expert_coverage_per_group"] = expert_coverage(
            m.experts, m.top, p.batch*p.ep)
    for phase, times, work in (("prefill", result.prefill_ms, result.prefill_work),
                               ("decode", result.decode_ms, result.decode_work)):
        if times:
            report[phase+"_top_ms"] = sorted(times.items(), key=lambda item: -item[1])[:5]
            local = work["local_ms"]
            comm = max(0, sum(times.values())-local)
            report[phase+"_scenario_ms"] = dict(
                local=local, communication=comm, full_overlap=max(local, comm),
                serialized=local+comm, partial=overlap([local, comm], overlap_fraction))
    if not m.latent and result.decode_work:
        # Compare local matrix weight traffic against the history read across all layers.
        routed_layers = report["parameters"]["routed_layers"]
        accessed = 0
        for routed, count in ((False, m.layers-routed_layers), (True, routed_layers)):
            if count:
                for op in layer(m, p, routed, 2, True, w, kv, options.get("routing", "maximum")):
                    if op.matrix:
                        accessed += count*op.weights
        if m.experts:
            active = report["decode_expert_coverage_per_group"][options.get("routing", "maximum")]
            accessed -= (m.experts-active)/p.ep*3*m.hidden*(m.expert_dim//p.tp)*routed_layers
        threshold = accessed*w/per_position
        report["kv_crossover_history"] = threshold
        report["kv_crossover_reachable"] = threshold <= min(m.context-1, (m.window or m.context)-1)
    return report


def sensitivity(model, plan, axis, values, **options):
    """Change one workload, hardware or parallel parameter at a time."""
    rows = []
    for value in values:
        p, opts = plan, options.copy()
        if axis in vars(plan):
            p = replace(plan, **{axis: value})
        elif axis in DEVICE_FIELDS:
            opts["device"] = replace(opts.get("device", DEVICES["h100"]), **{axis: value})
        elif axis in ("prompt", "output", "dtype", "kv_dtype", "routing", "block",
                      "prefix", "topology", "reserve"):
            opts[axis] = value
        else:
            raise ValueError(f"Unknown sensitivity axis: {axis}")
        try:
            r = predict(model, p, **opts)
        except Incompatible:
            rows.append(dict(value=value, status="incompatible"))
            continue
        rows.append(dict(value=value, status="ok" if r.fits else "oom",
                         cards=p.cards, requests=p.requests, ttft_ms=r.ttft_ms,
                         tpot_ms=r.tpot_ms, tps=r.output_tps, peak_gib=r.peak.total/GIB))
    return rows


DEVICE_FIELDS = frozenset(vars(DEVICES["h100"]))


def scaling(model, plans, *, mode="strong", **options):
    """Compare to the first feasible plan, checking workload equivalence."""
    if mode not in ("strong", "weak"):
        raise ValueError("mode must be strong or weak")
    plans = list(plans)
    dimensions(plans=len(plans))
    base = plans[0]
    rows = []
    for p in plans:
        ratio = p.cards/base.cards
        target = base.requests if mode == "strong" else base.requests*ratio
        if p.requests != target:
            raise ValueError("strong requires fixed requests, weak requires fixed requests/card")
        r = predict(model, p, **options)
        if not r.fits:
            raise ValueError("Scaling requires feasible plans")
        if not rows:
            baseline = r.output_tps
        gain = r.output_tps/baseline
        rows.append(dict(cards=p.cards, requests=p.requests, throughput_gain=gain,
                         efficiency=gain/ratio, tps=r.output_tps))
    return rows


def max_batch(model, plan=Plan(), *, limit=65536, max_ttft_ms=None, max_tpot_ms=None, **options):
    """Largest feasible integer batch in [1, limit], zero if none."""
    dimensions(limit=limit)
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo+hi+1)//2
        r = predict(model, replace(plan, batch=mid), **options)
        if (r.fits and (max_ttft_ms is None or r.ttft_ms <= max_ttft_ms)
                and (max_tpot_ms is None or (r.tpot_ms or 0) <= max_tpot_ms)):
            lo = mid
        else:
            hi = mid-1
    return lo
