"""Redistribute live cache rows between two disjoint device groups."""
from collections import Counter, defaultdict
from dataclasses import asdict
from math import ceil, lcm

from .config import DEVICES, Plan
from .core import dimensions
from .precision import kv_width
from .schedule import Incompatible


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
               startup_us=0., routes=None, row_start=0, include_state=True, layer=None):
    """One synchronous import. Routes are (source group, target group, requests)."""
    from .planner import validate

    dimensions(tokens=tokens, block=block)
    if tokens > model.context or kv_dtype not in ("bf16", "fp16", "fp8", "int8"):
        raise ValueError("invalid cache length or precision")
    if not 0 <= startup_us < float("inf") or type(page_bytes) is not int or page_bytes < 0:
        raise ValueError("invalid reshard startup or page width")
    for plan in (source, target):
        if not isinstance(plan, Plan):
            raise ValueError("expected source and target Plan")
        validate(model, plan)
        copies = plan.tp if model.latent else max(1, plan.tp//model.kv_heads)
        if plan.tp % plan.dcp or copies % plan.dcp:
            raise Incompatible("DCP cannot partition available KV copies")
    width = kv_width(model, kv_dtype, kv_group_size)
    unit = round(width*(model.latent+model.rope+model.index_dim if model.latent else 2*model.dim))
    heads = 1 if model.latent else model.kv_heads
    local_heads = max(1, heads//target.tp)
    if type(row_start) is not int or not 0 <= row_start < tokens:
        raise ValueError("invalid first transferred position")
    start = max(row_start, tokens-model.window) if model.window else row_start
    intersections = position_counts(start, tokens, source.kv_ranks, target.kv_ranks)
    depth = model.layers
    if layer is not None and (type(layer) is not int or not 0 <= layer < depth):
        raise ValueError("invalid KV layer")
    stages = Counter((_stage(i, source, depth), _stage(i, target, depth),
                      bool(model.layer_types and model.layer_types[i] == "linear_attention"))
                     for i in (range(depth) if layer is None else [layer]))
    state = (4*model.value_heads*model.key_dim*model.value_dim+
             2*model.conv_kernel*(2*model.key_heads*model.key_dim+model.value_heads*model.value_dim))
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
        seen = set()
        for (i, j, recurrent), layers in stages.items():
            old = _owners(model, source, i, *divmod(src, source.ep), topology)
            new = _owners(model, target, j, *divmod(dst, target.ep), topology)
            if recurrent:
                if not include_state:
                    continue
                pieces = lcm(source.tp, target.tp)
                for h in range(pieces):
                    send(old[None, h*source.tp//pieces], new[None, h*target.tp//pieces],
                         batch*layers*(state//pieces))
                state_total += batch*layers*state*target.prefill_ranks
                continue
            for a, b, rows in intersections:
                for head in range(heads):
                    send(old[a, head], new[b, head], batch*layers*rows*unit)
            copies = target.tp*target.prefill_ranks//target.kv_ranks
            kv_total += batch*layers*(tokens-start)*unit*local_heads*copies
            if j not in seen and page_bytes:
                for t in range(target.tp):
                    for gpu in new[None, t]:
                        tables[offset+gpu] += batch*pages*page_bytes
                seen.add(j)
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
