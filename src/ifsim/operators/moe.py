"""Integer MoE routing, grouped kernels and a two-engine EP pipeline."""
from dataclasses import dataclass, replace
from math import isfinite

from ifsim.operators.blocks import Op, swiglu
from ifsim.hardware.device import WIDTH
from ifsim.hardware.core import Work, dimensions
from ifsim.hardware.execution import Scenario, kernel_cost
from ifsim.operators.precision import quantized_linear

PLACEMENTS = ("contiguous", "striped")


@dataclass(frozen=True)
class MoEConfig:
    hot_fraction: float = 0
    placement: str = "contiguous"
    chunks: int = 1
    overlap: float = 0
    startup_us: float = 0
    hot_schedule: tuple[float, ...] = ()
    hot_stride: int = 0

    def __post_init__(self):
        dimensions(chunks=self.chunks)
        if (not isinstance(self.hot_schedule, (tuple, list)) or
                any(type(x) not in (int, float) or not isfinite(x) or not 0 <= x <= 1
                    for x in self.hot_schedule)):
            raise ValueError("hot_schedule requires fractions in [0,1]")
        object.__setattr__(self, "hot_schedule", tuple(self.hot_schedule))
        if type(self.hot_stride) is not int or self.hot_stride < 0:
            raise ValueError("hot_stride must be a nonnegative integer")
        if self.placement not in PLACEMENTS:
            raise ValueError("unknown expert placement")
        for name in ("hot_fraction", "overlap", "startup_us"):
            x = getattr(self, name)
            if type(x) not in (int, float) or not isfinite(x) or x < 0 or (name != "startup_us" and x > 1):
                raise ValueError("invalid MoE "+name)


    def hotspot(self, step, experts):
        if type(step) is not int or step < 0:
            raise ValueError("round index must be a nonnegative integer")
        fraction = (self.hot_schedule[min(step, len(self.hot_schedule)-1)]
                    if self.hot_schedule else self.hot_fraction)
        return fraction, step*self.hot_stride % experts


def expert_routes(tokens, experts, top, ep, config=MoEConfig(), *, step=0):
    """Per-chunk local expert rows and source × destination assignments.

    Hot tokens select [0,K). Other tokens consume consecutive K-tuples from a
    cyclic stream. Prefix counts preserve the routes under re-chunking.
    """
    dimensions(experts=experts, top=top, ep=ep)
    counts = (tokens,)*ep if type(tokens) is int else tokens
    if (not isinstance(counts, (tuple, list)) or len(counts) != ep
            or any(type(n) is not int or n < 0 for n in counts) or not sum(counts)):
        raise ValueError("supply positive tokens or a nonempty EP load vector with one count per rank")
    fraction, offset = config.hotspot(step, experts)
    if top > experts or experts % ep:
        raise ValueError("invalid expert count or top-k")
    local = experts//ep
    chunks = min(max(counts), config.chunks)
    for j in range(chunks):
        prefix = 0
        rows = [[0]*local for _ in range(ep)]
        flow = [[0]*ep for _ in range(ep)]
        for src, size in enumerate(counts):
            a, b = prefix+j*size//chunks, prefix+(j+1)*size//chunks
            prefix += size
            if a == b:
                continue
            first, last = int(a*fraction+0.5), int(b*fraction+0.5)
            hot = last-first
            start = (a-first)*top % experts
            full, extra = divmod((b-a-hot)*top, experts)
            for e in range(experts):
                n = full+int((e-start) % experts < extra)+(hot if (e-offset) % experts < top else 0)
                if config.placement == "striped":
                    rank, slot = e % ep, e//ep
                else:
                    rank, slot = divmod(e, local)
                rows[rank][slot] += n
                flow[src][rank] += n
        yield max(map(sum, flow))//top, tuple(map(tuple, rows)), tuple(map(tuple, flow))


def exchange(flow, plan, topology):
    """Full-duplex endpoint bound, separate intra-node and inter-node fabrics."""
    ep = plan.ep
    send, recv = [[0]*ep for _ in range(2)], [[0]*ep for _ in range(2)]
    for src, row in enumerate(flow):
        for dst, n in enumerate(row):
            if src == dst:
                continue
            group = plan.tp*plan.prefill_ranks
            remote = int(bool(topology and src*group//topology.per_node != dst*group//topology.per_node))
            send[remote][src] += n
            recv[remote][dst] += n
    return tuple(max(max(tx), max(rx)) for tx, rx in zip(send, recv))


def pipeline(dispatch, compute, combine, fraction):
    """One network engine. D[i+1] and R[i-1] serialize beside compute[i]."""
    visible_d, visible_r = list(dispatch), list(combine)
    for i, cost in enumerate(compute):
        d = dispatch[i+1] if i+1 < len(dispatch) else 0
        r = combine[i-1] if i else 0
        if d+r:
            remaining = 1-fraction*min(cost, d+r)/(d+r)
            if d:
                visible_d[i+1] *= remaining
            if r:
                visible_r[i-1] *= remaining
    return visible_d, visible_r


def grouped_cost(m, p, tokens, cfg, device, dtype, policies, profile, factors, topology,
                 detailed=False, fused=True, step=0, cuda=None, *, network=None, buffering=None, rank_cost=None, routing=None, layer=0, phase="prefill", owners=()):
    """One layer. Model critical compute rank and critical fabric endpoints independently."""
    h, inner, local = m.hidden, m.expert_dim//p.tp, m.experts//p.ep
    base = device.hardware()
    factors = factors or Scenario()
    width = WIDTH[dtype]
    cache = {}
    weights = {}
    for name, k, n in (("gate_up", h, 2*inner), ("down", inner, h)):
        q = policies[name]
        weights[name] = q.storage(k, n) if q else (width*k*n, 0, 0)
    weight_bytes = sum(sum(parts) for parts in weights.values())

    def price_rank(rows, identities=()):
        key = rows, identities
        if key in cache:
            return cache[key]
        ops = []
        scratch = 0
        active, total = len(rows), sum(rows)

        def emit(op, hw=base, packed=None, size=2):
            shape = (*op.shape, rows) if op.matrix and profile else ()
            price = kernel_cost(op.work, hw, profile, factors, shape, packed, size, cuda, op.name, buffering)
            if op.matrix:
                # Isolate the B operand from A/C and the compressed source
                # fetch; separate dequantization reads packed bytes once.
                k, n = op.shape[1:3]
                a = 2*total*k if packed is None else packed
                b = op.work.hbm_bytes-a-2*total*n
                extra = b*(price.get("row_tiles", active)/active-1)
                price = dict(price, expert_ids=identities, group_rows=rows, operand_bytes=size, input_bytes=packed, operand_b_l2_bytes=b+extra,
                             operand_b_hbm_bytes=b+(1-factors.l2_reuse)*extra)
            ops.append((op, hw, price))

        # Receive permutation and inverse permutation, including 32-bit offsets.
        permute = Work(total, total*(4*h+4), scalar=True)
        emit(Op("expert_permute", permute))
        for op in swiglu(total, h, inner, width, max(local, active), active, detailed=detailed, fused=fused):
            name = op.name
            op = replace(op, name="expert_"+name)
            if not op.matrix:
                emit(op)
                continue
            q = policies[name]
            if not q:
                emit(op, device.hardware(dtype), size=1 if dtype == "fp8" else 2)
                continue
            _, k, n, _, _ = op.shape
            cost = quantized_linear(total, k, n, q, active)
            scratch = max(scratch, cost.scratch)
            if cost.conversion.hbm_bytes:
                suffix = ".quantize" if q.native else ".dequantize"
                emit(Op(op.name+suffix, cost.conversion))
            emit(replace(op, work=cost.gemm), device.hardware(cost.compute),
                 cost.scratch if q.native and q.mode == "separate" else None,
                 WIDTH[q.activation] if q.native else 2)
        emit(Op("expert_unpermute", permute))
        duration = rank_cost(ops) if rank_cost else sum(x[2]["us"] for x in ops)
        cache[key] = duration, ops, scratch
        return cache[key]

    stages = []
    peak_rows = peak_scratch = peak_wire = 0
    wire_by_rank = [0]*p.ep
    rows_by_rank = [0]*p.ep
    explicit = routing.bind(owners,layer, step, phase) if routing else ()
    if explicit:
        from .routing import assign
        counts = (tokens,)*p.ep if isinstance(tokens, int) else tokens
        batches = assign(routing, explicit, counts, m.experts, m.top, cfg.placement, cfg.chunks)
    else:
        batches = ((*v, None) for v in expert_routes(tokens, m.experts, m.top, p.ep, cfg, step=step))
    offsets=[0]*len(owners)
    for n, loads, flow, route in batches:
        rank_rows = tuple(map(sum, loads))
        active = tuple(sum(x > 0 for x in row) for row in loads)
        ranks = [price_rank(tuple(sorted(x for x in row if x)),
                            tuple(i for i,x in enumerate(row) if x) if explicit else ()) if num else (0, [], 0)
                 for row, num in zip(loads, active)]
        rank = max(range(p.ep), key=lambda i: ranks[i][0])
        compute, ops, _ = ranks[rank]
        intra, inter = exchange(flow, p, topology)

        def transfer(size, intra=intra, inter=inter):
            link = intra*size/base.link
            net = inter*size/topology.network_rate(p) if inter else 0
            return (link+net)*1e6+(cfg.startup_us if intra+inter else 0)

        received = max(rank_rows)
        peak_scratch = max(peak_scratch, *(x[2] for x in ranks))
        peak_rows = max(peak_rows, received)
        if p.ep > 1:
            peak_wire = max(peak_wire, (n*m.top+received)*(4*h+8))
        for i, received_i in enumerate(rank_rows):
            rows_by_rank[i] = max(rows_by_rank[i], received_i)
            if p.ep > 1:
                wire_by_rank[i] = max(wire_by_rank[i], (sum(flow[i])+received_i)*(4*h+8))
        assignments = sum(rank_rows)
        detail = dict(tokens=n, overlap=cfg.overlap, source_tokens=tuple(sum(row)//m.top for row in flow),
                      rows=loads, flow=flow, rank_rows=rank_rows, active=active,
                      rank_scratch=tuple(x[2] for x in ranks),
                      critical_rank=rank, rank_us=tuple(x[0] for x in ranks),
                      rank_weight_bytes=tuple(a*weight_bytes for a in active),
                      imbalance=received*p.ep/max(1, assignments),
                      expert_imbalance=max(map(max, loads))*m.experts/max(1, assignments),
                      intra_rows=intra, inter_rows=inter,
                      dispatch_us=transfer(2*h+8), combine_us=transfer(2*h), compute_us=compute)
        if route:
            detail["routing"] = dict(route, phase=phase, step=step, layer=layer, flow=flow,
                                     rank_rows=rank_rows, critical_rank=rank,
                                     weight_bytes=tuple(v*weight_bytes for v in active),
                                     replica_bytes=max(route["replicas"])*weight_bytes,
                                     precision=tuple(q.weight if q else dtype for q in policies.values()))
            detail["source_tokens"] = route["source_tokens"]
            if owners:
                detail["routing"]["request_nodes"]=[
                    items[start:start+count] for items,start,count in zip(owners,offsets,route["source_tokens"])]
                offsets=[a+b for a,b in zip(offsets,route["source_tokens"])]
        if network and p.ep>1:
            from ifsim.distributed.physical import expert_quote
            for label,size in (("dispatch",2*h+8),("combine",2*h)):
                q=expert_quote(p,topology,base.link/1e9,network,flow,size,label=="combine")
                detail[label+"_us"]=q.ms*1000+(cfg.startup_us if q.flows else 0)
                detail[label+"_wire_bytes"]=q.wire
                if q.paths:
                    detail[label+"_paths"]=q.paths
                detail[label+"_flows"]=q.flows
        stages.append((detail, ops))
    visible_d, visible_r = pipeline([d["dispatch_us"] for d, _ in stages],
                                    [d["compute_us"] for d, _ in stages],
                                    [d["combine_us"] for d, _ in stages], cfg.overlap)
    for i, (detail, _) in enumerate(stages):
        detail.update(exposed_dispatch_us=visible_d[i], exposed_combine_us=visible_r[i])
    # Two exchange buffers for look-ahead, plus one active grouped FFN workspace.
    workspace = peak_wire*min(2, len(stages))+peak_rows*(2*(2*h+3*inner)+8)
    stages[0][0]["rank_workspace"] = tuple(
        wire*min(2, len(stages))+rows*(2*(2*h+3*inner)+8)
        for wire, rows in zip(wire_by_rank, rows_by_rank))
    return stages, weights, peak_scratch, workspace
