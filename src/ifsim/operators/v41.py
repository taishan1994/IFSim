"""DeepSeek V4.1 text backbone. One shared KV head per rank and two KV banks."""
from functools import lru_cache
from math import ceil

from ifsim.hardware.core import Work
from .blocks import Op, linear, moe
from .kernels import collective, elementwise, fused_add_rmsnorm
from .attention import split_reduction
from .sparse import causal_count


@lru_cache(maxsize=65536)
def span(history, query, ratio, window, top, tile, random_ids=False):
    """Causal pairs, score count and expected unique rows per query tile.

    No reuse assumption across different tiles. For sparse positions a tile
    uses either nested selections or an independent uniform approximation.
    """
    raw = causal_count(history, query, window)
    raw_reads = sparse_reads = 0

    def prefix(n, cap):
        if not ratio:
            return 0
        length = min(n, cap*ratio)
        groups, tail = divmod(length+1, ratio)
        return ratio*groups*(groups-1)//2 + groups*tail + (n-length)*cap

    selected = prefix(history+query, top)-prefix(history, top)
    scores = prefix(history+query, history+query)-prefix(history, history+query)
    for start in range(history, history+query, tile):
        stop = min(start+tile, history+query)
        raw_reads += stop-max(0, start+1-window)
        if ratio:
            size = stop//ratio
            if random_ids and size > top:
                # Expected union under independent uniform Top-K sets,
                # approximating the candidate population by the tile end.
                sparse_reads += size*(1-(1-top/size)**(stop-start))
            else:
                sparse_reads += min(top, size)
    new = (history+query)//ratio-history//ratio if ratio else 0
    return raw, selected, scores, raw_reads, sparse_reads, new


def block_ops(m, p, layer, spans, width, kv, config, routing, detailed, fused, reuse, ledger, count):
    ratio = m.compress_ratios[layer]
    h, d, hidden = m.heads//p.tp, m.dim, m.hidden
    t = sum(b*q for b, _, q, _ in spans)
    norm = Op("add_norm", fused_add_rmsnorm(t, hidden) if detailed else
              elementwise(t*hidden, inputs=2), hidden)
    reduce = collective("all_reduce", 2*t*hidden, p.tp)
    if not detailed:
        yield norm
    yield linear("q_down", t, hidden, m.q_rank, width)
    yield linear("q_up", t, m.q_rank, h*d, width)
    yield linear("kv_down", t, hidden, d, width)
    owner = layer in m.kv_source_layers
    index = layer in m.index_source_layers
    ih, di = m.index_heads//p.tp, m.index_dim
    raw = selected = scores = raw_load = new = 0
    sparse_load = 0
    partial = []
    for b, history, q, decoding in spans:
        tile = 1 if decoding else config.q_tile
        a, k, n, u, _, fresh = span(history, q, ratio, m.window, m.index_top, tile)
        raw += b*a
        selected += b*k
        scores += b*n
        raw_load += b*u
        new += b*fresh
        if decoding and config.backend == "split_kv":
            valid = min(history+q, m.window)+(min((history+q)//ratio, m.index_top) if ratio else 0)
            s = min(config.splits or 4, ceil(valid/config.kv_tile))
            if s > 1:
                partial.append((b*q*h, s))
    if owner:
        yield linear("compress_kv", t, hidden, d, width)
        if ratio > 1:
            yield linear("compress_gate", t, hidden, d, width)
            yield Op("compress_pool", Work(4*t*d, 4*t*d+2*new*d, scalar=True))
        # Keep even an idle source's weight resident on odd decode steps.
        if new:
            yield linear("index_key", new, d, di, width)
        else:
            yield Op("index_key", Work(), d*di)
    key_bytes = di/2 + ceil(di/32)
    if index:
        yield linear("index_query", t, m.q_rank, ih*di, width)
        yield linear("index_weight", t, hidden, ih, width)
        # Causal, float32 score reduction across TP heads before selection.
        keys = sum(b*((past+q)//ratio) for b,past,q,_ in spans)
        yield Op("v41_score", Work(2*ih*di*scores, 2*t*ih*(di+1)+keys*key_bytes+4*scores,
                                  auxiliary_ops=(3*ih-1)*scores))
        if scores:
            yield Op("index_reduce", collective("all_reduce", 4*scores, p.tp))
        if m.candidate_topk_blocks and layer == m.candidate_source_layer:
            blocks = ceil(scores/m.candidate_block_size)
            yield Op("candidate_blocks", Work(scores, 4*(scores+blocks), scalar=True))
        yield Op("v41_topk", Work(scores, 4*scores+8*selected, scalar=True))
        ledger["v41_index_rows"] += count*t
    writes = t*d*kv + (new*(d*kv+key_bytes) if owner else 0)
    yield Op("cache_store", Work(hbm_bytes=writes))
    # Reuse between heads via L2. Only the configured fusion group shares
    # sparse selections. Local contiguous windows share their entire union.
    if ratio:
        sparse_load = sum(b*span(past,q,ratio,m.window,m.index_top,
                          1 if dec else min(config.q_tile, config.dsa_fusion),
                          config.dsa_layout in ("scattered","striped"))[4] for b,past,q,dec in spans)
    pairs = raw+selected
    reads = (raw_load+sparse_load)*d*kv
    traffic = reads + (1-reuse)*(h*pairs*d*kv-reads)
    scratch = sum(4*bh*s*(d+2) for bh,s in partial)
    ledger["attention_workspace_bytes"] = max(ledger["attention_workspace_bytes"], scratch)
    ledger["attention_pairs"] += count*h*pairs
    ledger["v41_window_pairs"] += count*raw
    ledger["v41_sparse_pairs"] += count*selected
    ledger["v41_kv_bytes"] += count*traffic
    ledger["v41_window_rows_loaded"] += count*raw_load
    ledger["v41_sparse_rows_loaded"] += count*sparse_load
    ledger["v41_kv_bytes_no_reuse"] += count*h*pairs*d*kv
    ledger["v41_compressed_writes"] += count*new*owner
    name = "v41_decode" if all(x[3] for x in spans) else "v41_prefill"
    yield Op(name, Work(4*h*d*pairs, traffic+4*selected+2*t*h*d+(scratch + 2*(t*h-sum(bh for bh,_ in partial))*d),
                        auxiliary_ops=4*h*pairs, special=(("exp", h*pairs),)))
    for bh,s in partial:
        yield Op("split_kv_reduce", split_reduction(bh,s,d))
    groups = m.o_groups//p.tp
    yield linear("out_group", t*groups, h*d//groups, m.o_lora_rank, width, groups, groups)
    yield linear("out", t, groups*m.o_lora_rank, hidden, width)
    yield Op("attention_reduce", reduce)
    yield norm
    yield from moe(m,p,t,width,routing,detailed=detailed,fused=fused)
    yield Op("ffn_reduce", reduce)
    if detailed:
        yield norm
