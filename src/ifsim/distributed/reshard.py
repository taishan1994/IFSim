"""Redistribute live cache rows between two disjoint device groups."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from math import ceil, lcm

from ifsim.hardware.device import DEVICES
from ifsim.distributed.plan import Plan
from ifsim.hardware.core import dimensions
from ifsim.operators.precision import kv_width
from ifsim.serving.schedule import Incompatible


def _owners(model, plan, stage, replica, rank, topology):
    """Index physical copies by (position residue, global KV head)."""
    tp_step, cp_step = topology.strides(plan) if topology else (1, plan.tp)
    start = ((replica*plan.pp+stage)*plan.ep+rank)*plan.tp*plan.prefill_ranks
    keys = defaultdict(list)
    for t in range(plan.tp):
        heads = (range(1) if model.latent else
                 range(t*model.kv_heads//plan.tp, max(t*model.kv_heads//plan.tp+1,
                                                       (t+1)*model.kv_heads//plan.tp)))
        for c in range(plan.prefill_ranks):
            gpu = start+t*tp_step+c*cp_step
            residue = c % plan.cp+plan.cp*(t % plan.dcp)
            for head in heads:
                keys[residue, head].append(gpu)
            keys[None, t].append(gpu)
    return keys


def position_counts(start, end, old, new):
    """Exact residue intersections over the live half-open interval."""
    period = lcm(old, new)
    return [(i % old, i % new, len(range(i, end, period)))
            for i in range(start, min(end, start+period))]


def _stage(layer, plan, depth):
    n, tail = divmod(depth, plan.pp)
    cut = (n+1)*tail
    return layer//(n+1) if layer < cut else tail+(layer-cut)//n


def reshard_kv(model, source, target, tokens, *, device=DEVICES["h100"], topology=None,
               kv_dtype="bf16", kv_group_size=None, block=1, page_bytes=0,
               startup_us=0., routes=None, row_start=0, include_state=True, layer=None, custom=None):
    """One synchronous import. Routes are (source group, target group, requests)."""
    return _reshard_layout(**locals())


def _reshard_layout(model, source, target, tokens, *, device, topology, kv_dtype, kv_group_size,
                    block, page_bytes=0, startup_us, routes, row_start=0, include_state=True,
                    layer=None, custom=None, target_depths=None):
    from ifsim.planner import validate

    dimensions(tokens=tokens, block=block)
    if tokens > model.context or kv_dtype not in ("bf16", "fp16", "fp8", "int8"):
        raise ValueError("invalid cache length or precision")
    if not 0 <= startup_us < float("inf") or type(page_bytes) is not int or page_bytes < 0:
        raise ValueError("invalid reshard startup or page width")
    if type(row_start) is not int or not 0 <= row_start < tokens:
        raise ValueError("invalid first transferred position")
    depth = model.layers
    if layer is not None and (type(layer) is not int or not 0 <= layer < depth):
        raise ValueError("invalid KV layer")
    if not isinstance(source, Plan) or not isinstance(target, Plan):
        raise ValueError("expected source and target Plan")
    stages = Counter()
    dest=None
    if target_depths is not None:
        if len(target_depths)!=target.pp or sum(target_depths)!=depth or any(type(x) is not int or x<1 for x in target_depths):
            raise Incompatible("invalid target stage depths")
        dest=[i for i,n in enumerate(target_depths) for _ in range(n)]
    for idx in (range(depth) if layer is None else [layer]):
        shape, kind = custom[idx] if custom else (model, model.layer_types[idx] if model.layer_types else None)
        stages[_stage(idx, source, depth), dest[idx] if dest else _stage(idx, target, depth), kind == "linear_attention", shape] += 1
    for plan in (source, target):
        for _, _, recurrent, shape in stages:
            validate(shape, replace(plan, ep=1) if custom and not shape.experts else plan)
            if recurrent and (shape.key_heads % plan.tp or shape.value_heads % plan.tp):
                raise Incompatible("GDN state cannot be split across source or destination TP")
            copies = plan.tp if shape.latent else max(1, plan.tp//shape.kv_heads)
            if plan.tp % plan.dcp or (not recurrent and copies % plan.dcp):
                raise Incompatible("DCP cannot partition available KV copies")
    start = min(max(row_start, tokens-z.window) if z.window else row_start for _, _, _, z in stages)
    src_groups, dst_groups = source.dp*source.ep, target.dp*target.ep
    if routes is None:
        routes = [(j % src_groups, j, target.batch) for j in range(dst_groups)]
    flows, sent, received, tables = Counter(), Counter(), Counter(), Counter()
    kv_total = state_total = count = 0
    pages = ceil((tokens-start)/(target.kv_ranks*block))
    nodes = topology.per_node if topology else source.cards+target.cards
    # With a topology the two pools have aligned node allocations.
    offset = ceil(source.cards/nodes)*nodes if topology else source.cards

    def send(copies, destinations, amount):
        for dst in destinations:
            dest = offset+dst
            src = min(copies, key=lambda x: (sent[x], x))
            flows[src, dest] += amount
            sent[src] += amount
            received[dest] += amount

    for src, dst, batch in routes:
        dimensions(batch=batch)
        if not (0 <= src < src_groups and 0 <= dst < dst_groups):
            raise ValueError("invalid replica or EP index")
        count += batch
        seen = Counter()
        for (i, j, recurrent, z), layers in stages.items():
            old = _owners(z, source, i, *divmod(src, source.ep), topology)
            new = _owners(z, target, j, *divmod(dst, target.ep), topology)
            if recurrent:
                if not include_state:
                    continue
                state = (4*z.value_heads*z.key_dim*z.value_dim+
                         2*z.conv_kernel*(2*z.key_heads*z.key_dim+z.value_heads*z.value_dim))
                pieces = lcm(source.tp, target.tp)
                for h in range(pieces):
                    send(old[None, h*source.tp//pieces], new[None, h*target.tp//pieces],
                         batch*layers*(state//pieces))
                state_total += batch*layers*state*target.prefill_ranks
                continue
            first = max(row_start, tokens-z.window) if z.window else row_start
            width = kv_width(z, kv_dtype, kv_group_size)
            unit = round(width*(z.latent+z.rope+z.index_dim if z.latent else 2*z.dim))
            heads = 1 if z.latent else z.kv_heads
            local_heads = max(1, heads//target.tp)
            for a, b, rows in position_counts(first, tokens, source.kv_ranks, target.kv_ranks):
                for head in range(heads):
                    send(old[a, head], new[b, head], batch*layers*rows*unit)
            copies = target.tp*target.prefill_ranks//target.kv_ranks
            kv_total += batch*layers*(tokens-first)*unit*local_heads*copies
            layer_pages = ceil((tokens-first)/(target.kv_ranks*block))
            if layer_pages > seen[j] and page_bytes:
                for t in range(target.tp):
                    for gpu in new[None, t]:
                        tables[offset+gpu] += batch*(layer_pages-seen[j])*page_bytes
                seen[j] = layer_pages
    if not count:
        raise ValueError("expected nonempty routes")
    if sum(sent.values()) != kv_total+state_total:
        raise ArithmeticError("cache payload does not match destination layout")
    hw = device.hardware()
    tx = max(sent.values(), default=0)
    rx = max(received.values(), default=0)
    read_ms = 1000*tx/hw.hbm
    write_ms = 1000*max((received+tables).values(), default=0)/hw.hbm
    if topology:
        def peak_node(volumes):
            traffic = Counter()
            for gpu, volume in volumes.items():
                traffic[gpu//nodes] += volume
            return max(traffic.values(), default=0)
        link_ms = max(max(tx, rx)/topology.gpu_gbs,
                      max(peak_node(sent), peak_node(received))/topology.node_gbs)/1e6
    else:
        link_ms = 1000*max(tx, rx)/hw.link
    degree = max(max(Counter(x for x, _ in flows).values(), default=0),
                 max(Counter(y for _, y in flows).values(), default=0))
    startup_ms = degree*startup_us/1000
    return dict(source=asdict(source), target=asdict(target), requests=count, tokens=tokens,
                live_rows=tokens-start, source_cards=source.cards, target_cards=target.cards,
                target_offset=offset, pages_per_request=pages, table_bytes=sum(tables.values()),
                kv_bytes=kv_total, state_bytes=state_total, bytes=sum(sent.values()),
                max_send_bytes=tx, max_receive_bytes=rx, inter_node=bool(topology),
                flows=[dict(src=x, dst=y, bytes=v) for (x,y),v in sorted(flows.items())],
                read_ms=read_ms, write_ms=write_ms, link_ms=link_ms, startup_ms=startup_ms,
                ms=read_ms+write_ms+link_ms+startup_ms)
