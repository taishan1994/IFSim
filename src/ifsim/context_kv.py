"""Replicated queries against position-sharded MLA, sparse and window caches."""
from math import ceil, log2

from .attention import split_reduction
from .blocks import kv_heads
from .core import Work
from .execution import _cost
from .sparse import positions
from .schedule import Incompatible


def subset_counts(end, window, top, ranks, layout, sinks):
    """Return selected rows by owner. Scattered uses a balanced expectation."""
    count = min(window, end, top or end)
    if top and count < min(window, end) and layout == "scattered":
        return [count//ranks+int(i < count % ranks) for i in range(ranks)]
    runs = positions(end, window, count, layout, sinks)
    return [sum(len(range(lo+(r-lo) % ranks, hi, ranks)) for lo, hi in runs)
            for r in range(ranks)]


def sharded_ops(m, p, b, q, a, decode, cfg, block, width, group, hw, profile, scenario):
    """Price the busiest KV owner. All ranks retain Q and receive the final output."""
    k, heads = p.cp, m.heads//p.tp
    end, window = a+q, m.window or a+q
    hist = min(a, window-1)
    top = m.index_top
    pairs = [0]*k
    scores = choices = final = padded = 0
    qt = 1 if decode else cfg.q_tile
    for pos in range(a+1, end+1):
        length = min(pos, window)
        scores += ceil(length/k)
        choices += min(ceil(length/k), top)
        final += min(length, top)
        counts = subset_counts(pos, window, top, k, cfg.dsa_layout, cfg.dsa_sinks)
        for rank, count in enumerate(counts):
            pairs[rank] += count
        if cfg.backend != "ideal" and ((pos-a) % qt == 0 or pos == end):
            span = min(qt, (pos-a-1) % qt+1)
            union = min(length+span-1, pos)
            visible = min(ceil(union/k), top*span) if top else ceil(union/k)
            padded += qt*ceil(visible/cfg.kv_tile)*cfg.kv_tile
    selected = max(pairs)
    bh = b*heads
    def row(d):
        return d*width+(2*ceil(d/group) if group else 0)

    out = {}
    if top:
        key_read = b*ceil(hist/k)*row(m.index_dim)
        score = Work(2*b*scores*m.index_heads*m.index_dim,
                     2*b*q*m.index_heads*m.index_dim+key_read+4*b*scores)
        out["index_score"] = [("index_score", score, dict(index_candidates=b*scores,
                                history_read_bytes=key_read), None)]
        candidates = b*choices
        exchange = 8*candidates*(k-1)
        out["index_topk"] = [
            ("index_topk", Work(b*scores*ceil(log2(top+1)), 4*b*scores+8*candidates, scalar=True), None, None),
            ("cp_topk_gather", Work(link_bytes=exchange), None, None),
            ("cp_topk_merge", Work(k*candidates*ceil(log2(top+1)), 8*(k*candidates+b*final), scalar=True),
             dict(index_selected=b*final, workspace_bytes=8*(k*candidates+b*final)), None)]

    if m.latent:
        name = "mla_decode" if decode else "mla_prefill"
        dq = m.rope+(m.latent if decode else m.nope)
        dv = m.latent if decode else m.value
        read = b*max(subset_counts(a, max(0, window-1), max(0, top-1), k,
                                   cfg.dsa_layout, cfg.dsa_sinks))*row(m.latent+m.rope) if (
            decode and hist and top != 1) else 0
        if not decode and hist:
            size = b*ceil(hist/k)*row(m.latent+m.rope)
            out["latent_read"] = [("latent_read", Work(hbm_bytes=size),
                                   dict(history_read_bytes=size), None)]
        loads = read if decode else 2*bh*ceil((hist+q)/k)*(dq+dv)
    else:
        name, dq, dv = "attention", m.dim, m.dim
        size = 2*b*kv_heads(m,p)*row(m.dim)
        read = ceil(hist/k)*size
        loads = read+(0 if decode else 2*ceil(q/k)*size)
    partial = 4*bh*q*(dv+2)
    pages = b*ceil((hist+q)/(block*k)) if cfg.paged else 0
    traffic = loads+2*bh*q*dq+partial+pages*cfg.page_bytes
    core = Work(2*bh*(padded or selected)*(dq+dv), traffic, special=(("exp", bh*selected),))
    stats = dict(backend=cfg.backend, pairs=bh*selected, padded_pairs=bh*(padded or selected),
                 kv_load_bytes=loads, page_lookups=pages, page_bytes=pages*cfg.page_bytes,
                 history_read_bytes=read, workspace_bytes=partial*k, kv_ranks=k,
                 rank_pairs=pairs, query=q, history=a, decode=decode)
    if cfg.backend != "ideal":
        shared = 2*(qt*dq+cfg.kv_tile*(dq+dv))
        if profile and shared > min(profile.smem_per_cta, profile.smem_per_sm):
            raise Incompatible("sharded attention tile exceeds shared memory per CTA")
        stats.update(ctas=bh*ceil(q/qt), shared_per_cta=shared)
    estimate = _cost(core, hw, profile, scenario, core.flops, traffic, traffic, 0,
                     scalar_ops=4*bh*selected)
    out[name] = [(name, core, stats, estimate),
                 ("cp_partial_gather", Work(link_bytes=partial*(k-1)), None, None),
                 ("cp_softmax_merge", split_reduction(bh*q, k, dv), None, None)]
    return out
