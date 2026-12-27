"""Position-sharded MLA, sparse and window caches, with optional query stripes."""
from math import ceil, log2

from ifsim.operators.attention import local_splits, nested_workspace, split_reduction
from ifsim.operators.blocks import kv_heads
from ifsim.hardware.core import Work
from ifsim.hardware.execution import _cost
from ifsim.distributed.sparse import distributed_core, reorder
from ifsim.operators.sparse import positions
from ifsim.serving.schedule import Incompatible


def subset_counts(end, window, top, ranks, layout, sinks):
    """Return selected rows by owner. Scattered uses a balanced expectation."""
    count = min(window, end, top or end)
    if top and count < min(window, end) and layout == "scattered":
        return [count//ranks+int(i < count % ranks) for i in range(ranks)]
    runs = positions(end, window, count, layout, sinks)
    return [sum(len(range(lo+(r-lo) % ranks, hi, ranks)) for lo, hi in runs)
            for r in range(ranks)]


def sharded_ops(m, p, b, q, a, decode, cfg, block, width, group, hw, profile, scenario, stripe=None):
    """Price the busiest KV owner. All ranks retain Q and receive the final output."""
    # Prefill reconstructs TP-local KV heads, so gather latent history within
    # each DCP group first. Decode shares projected Q instead, leaving KV local.
    sparse = m.index_top and cfg.dsa_enabled
    if sparse and not decode and p.pcp > 1 and stripe is None:
        # PCP members may touch different runs even for the same query count.
        def duration(table):
            return sum(est["us"] if est else w.on(hw).us for seq in table.values()
                       for _, w, _, est in seq)
        candidates = [sharded_ops(m, p, b, q, a, decode, cfg, block, width, group,
                                  hw, profile, scenario, i) for i in range(min(p.pcp, q))]
        chosen = max(candidates, key=duration)
        # All ranks reserve enough memory for the largest workspace.
        peak = max(s.get("workspace_bytes", 0) for t in candidates for seq in t.values()
                   for _, _, s, _ in seq if s)
        for name, _, s, _ in chosen["mla_prefill"]:
            if name == "mla_prefill":
                s["workspace_bytes"] = peak
        return chosen
    dcp = p.dcp if decode else 1
    k, heads = p.cp*dcp, m.heads//p.tp*dcp
    pcp = 1 if decode else p.pcp
    full_query = q
    end, window = a+q, m.window or a+q
    q = ceil(full_query/pcp)
    first = end-(q-1)*pcp
    if stripe is not None:
        first = a+stripe+1
        q = len(range(first, end+1, pcp))
    hist = min(a, window-1)
    top = m.index_top
    pairs = [0]*k
    scores = choices = final = padded = 0
    qt = 1 if decode else cfg.q_tile
    for pos in range(first, end+1, pcp):
        length = min(pos, window)
        scores += ceil(length/k)
        choices += min(ceil(length/k), top)
        final += min(length, top)
        counts = subset_counts(pos, window, top, k, cfg.dsa_layout, cfg.dsa_sinks)
        for rank, count in enumerate(counts):
            pairs[rank] += count
        if cfg.backend != "ideal" and (((pos-first)//pcp+1) % qt == 0 or pos+pcp > end):
            span = (pos-first)//pcp % qt+1
            union = min(length+(span-1)*pcp, pos)
            visible = min(ceil(union/k), top*span) if top else ceil(union/k)
            if decode:
                visible = max(counts)
            padded += qt*ceil(visible/cfg.kv_tile)*cfg.kv_tile
    selected = max(pairs)
    bh = b*heads

    def row(d):
        return d*width+(2*ceil(d/group) if group else 0)

    out = {}

    def gather(prefix, unit):
        steps = []
        if dcp > 1:
            steps.append(("dcp_"+prefix, Work(link_bytes=unit*(dcp-1)), None, None))
        if p.cp > 1:
            steps.append(("cp_"+prefix, Work(link_bytes=unit*dcp*(p.cp-1)), None, None))
        return steps

    if top:
        key_read = b*ceil(hist/k)*row(m.index_dim)
        score = Work(2*b*scores*m.index_heads*m.index_dim,
                     2*b*q*m.index_heads*m.index_dim+key_read+4*b*scores)
        out["index_score"] = [("index_score", score, dict(index_candidates=b*scores,
                                history_read_bytes=key_read), None)]
        candidates = b*choices
        exchange = gather("topk_gather", 8*candidates)
        out["index_topk"] = [
            ("index_topk", Work(b*scores*ceil(log2(top+1)), 4*b*scores+8*candidates, scalar=True), None, None),
            *exchange]
        if k > 1:
            out["index_topk"].append(("cp_topk_merge", Work(k*candidates*ceil(log2(top+1)),
                                      8*(k*candidates+b*final), scalar=True),
                                      dict(index_selected=b*final, workspace_bytes=8*(k*candidates+b*final)), None))
        else:
            out["index_score"][0][2]["index_selected"] = b*final

    if m.latent:
        name = "mla_decode" if decode else "mla_prefill"
        dq = m.rope+(m.latent if decode else m.nope)
        dv = m.latent if decode else m.value
        read = 0
        if decode:
            # The newest selected position is on chip. Remove that exact row,
            # including when selected positions span several disjoint bands.
            if top and cfg.dsa_layout == "scattered":
                prior = ceil((min(top, end, window)-1)/k)
            else:
                prior = max(n-int(i == a % k) for i, n in enumerate(pairs))
            read = b*prior*row(m.latent+m.rope)
        if not decode and hist:
            size = b*ceil(hist/k)*row(m.latent+m.rope)
            out["latent_read"] = [("latent_read", Work(hbm_bytes=size),
                                   dict(history_read_bytes=size), None)]
        loads = read if decode else 2*bh*ceil((hist+full_query)/k)*(dq+dv)
    else:
        name, dq, dv = "attention", m.dim, m.dim
        size = 2*b*kv_heads(m,p)*row(m.dim)
        read = ceil(hist/k)*size
        loads = read+(0 if decode else 2*ceil(q/k)*size)
    splits = local_splits(cfg, selected) if decode else 1
    partial = 4*bh*q*(dv+2)
    pages = b*ceil((hist+full_query)/(block*p.kv_ranks)) if cfg.paged else 0
    traffic = loads+2*bh*q*dq*splits+(partial*splits if k > 1 else 2*bh*q*dv)+pages*cfg.page_bytes
    local_output = 2*bh*ceil(full_query/pcp)*dv
    workspace = partial*k if k > 1 else 0
    if decode:
        workspace = nested_workspace(bh, dv, k, splits, dcp)
        if dcp > 1:
            workspace += 2*bh*(dq-dv)
    if pcp > 1:
        workspace = max(workspace, local_output*pcp)
    history_buffer = 0
    if not decode and hist and p.dcp > 1:
        latent_row = row(m.latent+m.rope)+row(m.index_dim)
        piece = b*ceil(hist/p.kv_ranks)*latent_row
        history_buffer = piece*p.dcp
        first_op = "index_score" if top else "latent_read"
        out[first_op].insert(0, ("dcp_history_gather", Work(link_bytes=piece*(p.dcp-1)), None, None))
        if top and k > 1:
            out["index_topk"][-1][2]["workspace_bytes"] += history_buffer
    if sparse and cfg.dsa_sort != "presorted" and top > 1 and window > top:
        sorted_rows = b*sum(pos > top for pos in range(first, end+1, pcp))
        if sorted_rows:
            ordered = reorder(sorted_rows, top, cfg, hw, profile, scenario)
            ordered[2]["workspace_bytes"] += history_buffer
            out["index_topk"].append(ordered)
    core = Work(2*bh*(padded or selected)*(dq+dv), traffic,
                special=(("exp", bh*selected), ("reciprocal", bh*q if k == 1 else 0)))
    scalar = 4*bh*selected+(bh*q*dv if k == 1 else 0)
    stats = dict(backend=cfg.backend, pairs=bh*selected, padded_pairs=bh*(padded or selected),
                 kv_tiles=bh*padded//(qt*cfg.kv_tile), scalar_ops=scalar,
                 kv_load_bytes=loads, page_lookups=pages, page_bytes=pages*cfg.page_bytes,
                 history_read_bytes=read, workspace_bytes=workspace+history_buffer, kv_ranks=k,
                 local_query=q, splits=splits, query_groups=pcp, cache_shards=p.kv_ranks,
                 rank_pairs=pairs, query=full_query, history=a, decode=decode)
    parallel = 1
    if cfg.backend != "ideal" and not sparse:
        shared = 2*(qt*dq+cfg.kv_tile*(dq+dv))
        if profile and shared > min(profile.smem_per_cta, profile.smem_per_sm):
            raise Incompatible("sharded attention tile exceeds shared memory per CTA")
        ctas = bh*ceil(q/qt)*splits
        if decode:
            parallel = min(1, ctas/(cfg.saturation_ctas or (profile.sms if profile else 1)))
        stats.update(ctas=ctas, shared_per_cta=shared, parallel_fraction=parallel)
    estimate = _cost(core, hw, profile, scenario, core.flops, traffic, traffic, 0,
                     scalar_ops=scalar, parallel=parallel)
    ops = out[name] = []
    if sparse:
        stats["pcp_rank"] = stripe or 0
        core, stats, estimate, union = distributed_core(
            cfg=cfg, b=b, heads=heads, q=q, first=first, stride=pcp, pairs=pairs,
            window=window, top=top, decode=decode, dq=dq, dv=dv,
            width=row(dq) if decode else 2*(dq+dv), block=block, splits=splits,
            fixed=traffic-loads, stats=stats, hw=hw, profile=profile, scenario=scenario)
        if union:
            ops.append(union)
    if dcp > 1:
        ops.append(("dcp_query_gather", Work(link_bytes=2*b*(heads//dcp)*dq*(dcp-1)), None, None))
    ops.append((name, core, stats, estimate))
    if splits > 1:
        ops.append(("split_kv_reduce", split_reduction(bh, splits, dv, normalize=False), None, None))
    if k > 1:
        ops.extend(gather("partial_gather", partial))
        ops.append(("cp_softmax_merge", split_reduction(bh*q, k, dv), None, None))
    if pcp > 1:
        ops.append(("pcp_output_gather", Work(link_bytes=local_output*(pcp-1)), None, None))
    return out
