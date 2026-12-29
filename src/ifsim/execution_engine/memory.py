"""Per-stage residency, KV and peak workspace."""
from dataclasses import dataclass
from math import ceil
from ..operators.attention import local_splits,nested_workspace
from ..operators.blocks import kv_heads
from ..operators.sparse import causal_count
from ifsim.distributed.context import split_dense

GIB = 2**30


@dataclass(frozen=True)
class Memory:
    weights: float
    cache: float
    activation: float
    reserve: float
    graph_pool: float = 0
    checkpoint: float = 0

    @property
    def total(self):
        return sum(vars(self).values())


def kv_row_width(m, p):
    return m.latent+m.rope+m.index_dim if m.latent else 2*kv_heads(m, p)*m.dim


def memory(m, p, seq, output, weight_bytes, kv, reserve, layers, routed, scratch_extra,
           block, prefix, rounds, gdn_count=0, state=0, logits=1, gather=False, last=True, chunk=64, background_length=0,
           lanes=None, reserved_pages=None, paused=0,
           attention_config=None, attention_workspace=0, moe_workspace=0, decoding=False, handoff=False, custom_tag=None, dense_split=None):
    # The last sampled token is never fed back through the model.
    rows = seq+max(output-1, 0)
    row = kv_row_width(m, p)
    rows = min(rows, m.window or rows)
    page_span = block*p.kv_ranks
    blocks = p.batch*ceil(rows/page_span) - (p.batch-1)*(prefix//page_span)
    bg = rounds[0].decode_batch
    blocks += bg*ceil(min(background_length, m.window or background_length)/page_span)
    if lanes is not None:
        blocks = reserved_pages
        state *= len(lanes)+paused
    cache = blocks*block*(layers-gdn_count)*row*kv + gdn_count*state
    if m.o_groups and m.compress_ratios:
        # One logical page spans full history. Only local windows rotate.
        full = blocks if lanes is not None else (
            p.batch*ceil((seq+max(output-1, 0))/page_span) + bg*ceil(background_length/page_span))
        streams = p.batch+bg if lanes is None else len(lanes)+paused
        ring = min(full, streams*ceil(m.window/page_span))
        sources = sum(ceil(full*block/m.compress_ratios[i]) for i in m.kv_source_layers)
        cache = ring*block*layers*m.dim*kv + sources*(m.dim*kv + m.index_dim/2 + ceil(m.index_dim/32))
        blocks = full
    if attention_config and layers > gdn_count:
        if attention_config.paged:
            # Logical page table entries are not shared even for shared KV payloads.
            entries = blocks+(p.batch-1)*(prefix//page_span)
            cache += entries*attention_config.page_bytes
        if lanes is None and attention_config.backend == "split_kv":
            def workspace(batch, length):
                span = min(length, m.window or length)
                if m.index_top:
                    span = min(span, m.index_top)
                if p.kv_ranks > 1:
                    owned = ceil(min(length, m.window or length)/p.kv_ranks)
                    candidates = min(owned, m.index_top)
                    if m.index_top:
                        owned = (ceil(span/p.kv_ranks) if attention_config.dsa_layout in ("scattered", "recent")
                                 else candidates)
                    bh = batch*(m.heads//p.tp)*p.dcp
                    scratch = nested_workspace(bh, m.latent or m.dim, p.kv_ranks,
                                               local_splits(attention_config, owned), p.dcp)
                    if m.latent and p.dcp > 1:
                        scratch += 2*bh*m.rope
                    if m.index_top:
                        scratch = max(scratch, 8*batch*(p.kv_ranks*candidates+span))
                    return scratch
                splits = local_splits(attention_config, span)
                return batch*(m.heads//p.tp)*splits*((m.latent or m.dim)+2)*4 if splits > 1 else 0
            attention_workspace = max(attention_workspace,
                                      workspace(p.batch, seq+output-1) if output > 1 else 0,
                                      workspace(bg, background_length))
        if (not lanes and attention_config.dsa_sort == "radix" and m.index_top > 1
                and (not m.window or m.window > m.index_top)):
            # The last Decode position may cross K after the midpoint sample.
            if output > 1 and seq+output-1 > m.index_top:
                attention_workspace = max(attention_workspace, 4*p.batch*m.index_top)
            if background_length > m.index_top:
                attention_workspace = max(attention_workspace, 4*bg*m.index_top)
        scratch_extra += attention_workspace
    # Peak scratch estimate for unfused projections and routing.
    degree = p.prefill_ranks if handoff or (split_dense(m, p) if dense_split is None else dense_split) else 1
    if lanes is not None:
        t = sum(ceil(x.query/degree) for x in lanes)
    else:
        t = max(p.batch*ceil(r.query/degree)+r.decode_batch for r in rounds)
    h = m.hidden
    heads = m.heads//p.tp
    qkv = (heads*(m.nope+m.rope+m.nope+m.value) + m.latent+m.rope+m.q_rank
           if m.latent else (heads+2*kv_heads(m, p))*m.dim)
    if m.layer_types or custom_tag:
        qkv = 2*(heads+kv_heads(m, p))*m.dim if layers > gdn_count else 0
        if gdn_count:
            qkv = max(qkv, 2*(m.key_heads*m.key_dim+m.value_heads*(m.value_dim+1))//p.tp)
    ffn = 3*m.intermediate//p.tp if routed < layers else 0
    if routed:
        ffn = max(ffn, 3*m.shared_dim//p.tp, m.experts if moe_workspace else
                  m.top*(2*h+3*m.expert_dim//p.tp)+m.experts)
    scratch = 2*t*(2*h+max(qkv, ffn))
    if routed and moe_workspace:
        scratch = max(scratch, 2*t*(2*h+m.experts)+moe_workspace)
    if not decoding and m.latent and (lanes or len(rounds) > 1 or rounds[0].history):
        def expanded_rows(q, history):
            return ceil((q+(min(history, m.window-1) if m.window else history))/p.cp)
        expanded = (sum(expanded_rows(x.query, x.history) for x in lanes if not x.decode) if lanes
                    else p.batch*max(expanded_rows(r.query, r.history) for r in rounds))
        # Historical latent rows are expanded again for each prefill chunk.
        scratch = max(scratch, 2*(t*(2*h+heads*(m.nope+m.rope)+m.latent+m.rope+m.q_rank)
                                 + expanded*heads*(m.nope+m.value)))
    if m.index_top:
        scores = max(max(p.batch*r.query*(r.history+r.query),
                         r.decode_batch*(r.decode_history+1)) for r in rounds)
        scores = max(scores, bg*background_length)
        if lanes:
            scores = sum(x.query*(x.history+x.query) for x in lanes)
        index_bytes = 4*scores
        if p.context_parallel or m.window or (attention_config and attention_config.backend != "ideal"):
            def index_space(q, history, decode=False):
                window = m.window or history+q
                if p.context_parallel:
                    owners = p.kv_ranks if decode else p.cp
                    queries = q if decode else ceil(q/p.pcp)
                    local = ceil(min(window, history+q)/owners)
                    # Bound all rows by the last visible span. With multiple
                    # owners candidate IDs are included in the gather workspace.
                    return queries*(4*local+(8*min(local, m.index_top) if owners == 1 else 0))
                valid = causal_count(history, q, window)
                selected = causal_count(history, q, min(window, m.index_top))
                return 4*valid+8*selected
            if lanes:
                index_bytes = sum(index_space(x.query, x.history, x.decode) for x in lanes)
            else:
                index_bytes = max(p.batch*index_space(r.query, r.history) for r in rounds)
                index_bytes = max(index_bytes, bg*index_space(1, max(0, background_length-1), True),
                                  p.batch*index_space(1, seq+output-2, True) if output > 1 else 0)
        scratch = max(scratch, index_bytes+2*t*(2*h+m.index_heads*m.index_dim))
    if gdn_count:
        # Two FP32 chunk matrices plus transformed K and V for all padded chunks.
        padded = 0 if decoding else p.batch*ceil(max(r.query for r in rounds)/(degree*chunk))*chunk
        if lanes:
            padded = sum(ceil(x.query/(degree*chunk))*chunk for x in lanes if not x.decode)
        scratch = max(scratch, 4*padded*(m.value_heads//p.tp)*(2*chunk+m.key_dim+m.value_dim)
                      + 2*t*(2*h+qkv))
    if last or (not m.layer_types and logits == 1 and not gather):
        projected = max(r.logits_rows for r in rounds)
        scratch = max(scratch, 2*projected*ceil(m.vocab/p.tp)*(p.tp if gather else 1))
    return Memory(weight_bytes, cache, scratch+scratch_extra, reserve*GIB)
