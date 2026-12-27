"""Each entry describes a serial kernel and its resident local matrix elements."""
from dataclasses import dataclass, replace

from . import kernels as K
from .core import Work, dimensions
from .sparse import causal_count
from .theory import expert_coverage
from .kernels import attention, collective, elementwise, topk


@dataclass(frozen=True)
class Op:
    name: str
    work: Work
    weights: int = 0
    matrix: bool = False
    # M, K, N, resident copies, expected active copies on this rank.
    shape: tuple = ()
    background: bool = False
    span: tuple = ()  # local batch, sequence, decode, history for ragged kernels


def linear(name, tokens, k, n, width, copies=1, active=1):
    """Mixed precision: packed weights, 16-bit input and output."""
    traffic = width*k*n*active + 2*tokens*(k+n)
    return Op(name, Work(2*tokens*k*n, traffic), copies*k*n, True,
              (tokens, k, n, copies, active))


def swiglu(tokens, hidden, intermediate, width=2, copies=1, active=1, *, detailed=False, fused=True):
    yield linear("gate_up", tokens, hidden, 2*intermediate, width, copies, active)
    n = tokens*intermediate
    if not fused:
        yield Op("silu", K.activation(n))
        yield Op("mul", elementwise(n, inputs=2, ops=1))
    else:
        yield Op("silu_mul", K.silu_and_mul(n) if detailed else elementwise(n, inputs=2))
    yield linear("down", tokens, intermediate, hidden, width, copies, active)


def moe(m, p, tokens, width, routing="maximum", *, detailed=False, fused=True):
    yield linear("router", tokens, m.hidden, m.experts, width)
    yield Op("route_topk", topk(tokens, m.experts, m.top))
    routed = tokens*m.top
    exchange = collective("all_to_all", routed*m.hidden*2, p.ep)
    yield Op("dispatch", exchange)
    local = m.experts//p.ep
    active = expert_coverage(m.experts, m.top, tokens*p.ep)[routing]/p.ep
    yield from swiglu(routed, m.hidden, m.expert_dim//p.tp, width, local, active,
                      detailed=detailed, fused=fused)
    yield Op("combine", exchange)
    yield Op("weighted_sum", elementwise(tokens*m.hidden, inputs=m.top))
    if m.shared_dim:
        yield from swiglu(tokens, m.hidden, m.shared_dim//p.tp, width, detailed=detailed, fused=fused)
        yield Op("shared_add", elementwise(tokens*m.hidden, inputs=2))


def dsa(m, batch, queries, length, width, kv):
    """Replicated indexer. Score all positions before sparse selection."""
    t = batch*queries
    yield linear("index_query", t, m.q_rank or m.hidden, m.index_heads*m.index_dim, width)
    yield linear("index_key", t, m.hidden, m.index_dim, width)
    yield linear("index_weight", t, m.hidden, m.index_heads, width)
    if m.window:
        history = length-queries
        scores = batch*causal_count(history, queries, m.window)
        selected = batch*causal_count(history, queries, min(m.index_top, m.window))
        traffic = (2*t*m.index_heads+kv*batch*length)*m.index_dim+4*scores
        yield Op("index_score", Work(2*scores*m.index_heads*m.index_dim, traffic))
        yield Op("index_topk", Work(hbm_bytes=4*scores+8*selected))
        return
    traffic = (2*t*m.index_heads + kv*batch*length)*m.index_dim + 4*t*length
    yield Op("index_score", Work(2*t*length*m.index_heads*m.index_dim, traffic))
    yield Op("index_topk", topk(t, length, min(length, m.index_top), width=4))


def mla(m, p, seq, decode, width, kv, history=0):
    """Reconstruct K/V for prefill, absorb the up projections during decode."""
    b, heads = p.batch, m.heads//p.tp
    q = 1 if decode else seq
    t, r, d = b*q, m.latent, m.nope+m.rope
    if m.q_rank:
        yield linear("q_down", t, m.hidden, m.q_rank, width)
    yield linear("q_up", t, m.q_rank or m.hidden, heads*d, width)
    yield linear("kv_down", t, m.hidden, r+m.rope, width)
    if m.window:
        history = min(seq-1 if decode else history, m.window-1)
        length = history+q
    else:
        length = seq-1 if decode else history+seq
    if m.index_top:
        yield from dsa(m, b, q, length, width, kv)
    limit = min(length, m.index_top or length)
    yield Op("cache_store", Work(hbm_bytes=b*((q+p.kv_ranks-1)//p.kv_ranks)*(r+m.rope+m.index_dim)*kv))
    if decode:
        yield linear("absorb_q", t*heads, m.nope, r, width, heads, heads)
        flops = 2*b*heads*limit*(2*r+m.rope)
        traffic = b*(limit-int(bool(m.window)))*(r+m.rope)*kv + 2*b*heads*(2*r+m.rope)
        yield Op("mla_decode", Work(flops, traffic))
        yield linear("expand_v", t*heads, r, m.value, width, heads, heads)
    else:
        # Reconstruct historical latent rows as well as the new chunk.
        if history:
            yield Op("latent_read", Work(hbm_bytes=b*history*(r+m.rope)*kv))
        yield linear("kv_up", b*((length+p.cp-1)//p.cp), r, heads*(m.nope+m.value), width)

        def pairs_until(n):
            span = min(n, limit)
            return span*(span+1)//2 + (n-span)*span
        pairs = causal_count(history, q, min(limit, m.window)) if m.window else pairs_until(length)-pairs_until(history)
        yield Op("mla_prefill", Work(2*b*heads*pairs*(d+m.value),
                                      4*t*heads*(d+m.value)))
    yield linear("out", t, heads*m.value, m.hidden, width)


def kv_heads(m, p):
    return max(1, m.kv_heads//p.tp)


def vocab_parallel_embedding(tokens, hidden, vocab, tp=1, width=2, *, detailed=True):
    dimensions(vocab=vocab, tp=tp)
    rows = (vocab+tp-1)//tp
    lookup = K.embedding(tokens, hidden, width, index_width=4 if detailed else 0,
                         output_width=2 if detailed else 0)
    yield Op("embedding", lookup, rows*hidden)
    yield Op("embedding_reduce", collective("all_reduce", 2*tokens*hidden, tp))


def lm_head(rows, hidden, vocab, tp=1, width=2, *, gather=False):
    dimensions(rows=rows, hidden=hidden, vocab=vocab, tp=tp)
    local = (vocab+tp-1)//tp
    yield linear("lm_head", rows, hidden, local, width)
    if gather:
        yield Op("logits_gather", collective("all_gather", 2*rows*local*tp, tp))


def attention_rows(m, p, seq, decode, kv, history, background, past):
    h, g = m.heads//p.tp, kv_heads(m, p)
    yield Op("attention", attention(p.batch, seq, h, g, m.dim,
                                    "decode" if decode else "prefill", kv,
                                    m.window or None, prefix=history))
    if decode:
        yield Op("cache_store", Work(hbm_bytes=2*p.batch*g*m.dim*kv))
    if background:
        yield Op("attention", attention(background, past+1, h, g, m.dim,
                                        "decode", kv, m.window or None), background=True)
        yield Op("cache_store", Work(hbm_bytes=2*background*g*m.dim*kv), background=True)


def gated_gqa(m, p, seq, decode=False, width=2, kv=2, *, history=0, background=0, past=0):
    """Local attention branch. The enclosing layer owns residuals and TP reduction."""
    dimensions(seq=seq, rotary_dim=m.rotary_dim)
    if m.heads % p.tp or max(p.tp, m.kv_heads) % min(p.tp, m.kv_heads):
        raise ValueError("TP cannot partition gated GQA heads")
    h, g = m.heads//p.tp, kv_heads(m, p)
    t = (p.batch if decode else p.batch*seq)+background
    yield linear("qz_kv", t, m.hidden, 2*(h+g)*m.dim, width)
    yield Op("qk_norm_rope", K.fused_qk_norm_rope(t, h+g, m.dim, m.rotary_dim), 2*m.dim)
    yield from attention_rows(m, p, seq, decode, kv, history, background, past)
    yield Op("sigmoid_mul", K.sigmoid_and_mul(t*h*m.dim))
    yield linear("out", t, h*m.dim, m.hidden, width)


def gdn(m, p, seq, decode=False, width=2, chunk=64, *, history=0, background=0):
    """Local delta branch, with FP32 state and BF16 convolution buffer."""
    dimensions(seq=seq, key_heads=m.key_heads, value_heads=m.value_heads, chunk=chunk)
    if m.key_heads % p.tp or m.value_heads % p.tp:
        raise ValueError("TP cannot partition GDN heads")
    b = p.batch
    s = 1 if decode else seq
    t = b*s+background
    g, h = m.key_heads//p.tp, m.value_heads//p.tp
    k, v = m.key_dim, m.value_dim
    channels = 2*g*k+h*v
    for name, n in (("qkv", channels), ("z", h*v), ("a", h), ("b", h)):
        yield linear("gdn_"+name, t, m.hidden, n, width)
    conv = K.causal_conv1d(b, s, channels, m.conv_kernel, decode=decode)
    if history:
        conv = replace(conv, hbm_bytes=conv.hbm_bytes+conv.state_bytes)
    yield Op("conv1d", conv, channels*m.conv_kernel)
    if background:
        yield Op("conv1d", K.causal_conv1d(background, 1, channels, m.conv_kernel,
                                          decode=True), background=True)
    yield Op("gdn_gate", K.gdn_gate(t, h), 2*h)
    yield Op("qk_l2", K.l2norm(2*t*g, k))
    if decode:
        yield Op("delta_step", K.recurrent_gated_delta_rule(b, h, k, v, key_heads=g))
    else:
        yield Op("delta_chunk", K.chunk_gated_delta_rule(b, s, h, k, v, chunk,
                                                        key_heads=g, initial=bool(history)))
    if background:
        yield Op("delta_step", K.recurrent_gated_delta_rule(background, h, k, v,
                                                           key_heads=g), background=True)
    yield Op("gated_norm", K.gated_rmsnorm(t*h, v), v)
    yield linear("gdn_out", t, h*v, m.hidden, width)


def layer_groups(m):
    if m.layer_types:
        return (("linear_attention", m.gdn_layers), ("full_attention", m.layers-m.gdn_layers))
    routed = sum(m.routed(i) for i in range(m.layers))
    return ((False, m.layers-routed), (True, routed))


def layer(m, p, routed, seq, decode, width, kv, routing="maximum", *,
          chunk=64, detailed=False, fused=True, history=0, background=0, past=0):
    t = (p.batch if decode else p.batch*seq)+background
    sync = collective("all_reduce", 2*t*m.hidden, p.tp)
    detailed = detailed or bool(m.layer_types)
    norm = Op("add_norm", K.fused_add_rmsnorm(t, m.hidden) if detailed else
              elementwise(t*m.hidden, inputs=2), m.hidden)
    if not detailed:
        yield norm
    if routed == "linear_attention":
        yield from gdn(m, p, seq, decode, width, chunk, history=history, background=background)
    elif routed == "full_attention":
        yield from gated_gqa(m, p, seq, decode, width, kv, history=history, background=background, past=past)
    elif m.latent:
        yield from mla(m, p, seq, decode, width, kv, history)
        if background:
            # Reconstructed and absorbed MLA have distinct projection graphs.
            for op in mla(m, replace(p, batch=background), past+1, True, width, kv):
                yield replace(op, background=True)
    else:
        h, g = m.heads//p.tp, kv_heads(m, p)
        yield linear("qkv", t, m.hidden, (h+2*g)*m.dim, width)
        yield from attention_rows(m, p, seq, decode, kv, history, background, past)
        yield linear("out", t, h*m.dim, m.hidden, width)
    yield Op("attention_reduce", sync)
    yield norm
    if routed is True or (isinstance(routed,str) and m.experts):
        yield from moe(m, p, t, width, routing, detailed=detailed, fused=fused)
    else:
        yield from swiglu(t, m.hidden, m.intermediate//p.tp, width, detailed=detailed, fused=fused)
    yield Op("ffn_reduce", sync)
    if detailed:
        yield norm


def packed_layer(m, p, kind, lanes, width, kv, routing, *, chunk, detailed, fused, local_tokens=None):
    """Pack token-wise kernels once. Keep attention and recurrence sequence-local."""
    from collections import Counter

    tokens = local_tokens or sum(x.query for x in lanes)
    local = {"attention", "cache_store", "conv1d", "delta_step", "delta_chunk",
             "index_score", "index_topk", "latent_read", "mla_prefill", "mla_decode",
             "kv_up", "absorb_q", "expand_v"}
    template = layer(m, p, kind, tokens, False, width, kv, routing,
                     chunk=chunk, detailed=detailed, fused=fused)
    for op in template:
        if op.name not in local:
            yield op
    groups = Counter((x.query, x.history, x.decode, getattr(x,"tree",())) for x in lanes)
    if kind == "linear_attention":
        groups = Counter((x.query, int(bool(x.history)), x.decode, ()) for x in lanes)
    projections = Counter()
    for (q, past, decode, tree), batch in groups.items():
        if tree and m.latent:
            raise ValueError("tree sparse attention requires standard KV heads")
        part = replace(p, batch=batch)
        seq, history = (past+1, 0) if decode else (q, past)
        if kind == "linear_attention":
            ops = gdn(m, part, seq, decode, width, chunk, history=history)
        elif m.latent:
            ops = mla(m, part, seq, decode, width, kv, history)
        else:
            ops = attention_rows(m, part, seq, decode, kv, history, 0, 0)
        for op in ops:
            if op.name not in local:
                continue
            if op.matrix:
                rows, *shape = op.shape
                projections[(op.name, *shape)] += rows
            else:
                if tree and op.name == "attention":
                    rows = (1, *tree)
                    pairs = sum(n*min(past+i+1, m.window or past+i+1) for i,n in enumerate(rows))
                    indices = sum(n*min(i+1, m.window or i+1) for i,n in enumerate(rows))
                    metadata = 4*batch*(q+1+indices)
                    op = Op("tree_attention", replace(op.work,
                            flops=4*batch*(m.heads//p.tp)*m.dim*pairs,
                            hbm_bytes=op.work.hbm_bytes+metadata, auxiliary_ops=batch*indices))
                yield replace(op, span=(batch, seq, decode, history))
    for (name, k, n, copies, active), rows in projections.items():
        yield linear(name, rows, k, n, width, copies, active)
