"""Each entry describes a serial kernel and its resident local matrix elements."""
from dataclasses import dataclass

from .core import Work
from .theory import expert_coverage
from .kernels import attention, collective, elementwise, topk


@dataclass(frozen=True)
class Op:
    name: str
    work: Work
    weights: int = 0
    matrix: bool = False


def linear(name, tokens, k, n, width, copies=1, active=1):
    """Mixed precision: packed weights, 16-bit input and output."""
    traffic = width*k*n*active + 2*tokens*(k+n)
    return Op(name, Work(2*tokens*k*n, traffic), copies*k*n, True)


def swiglu(tokens, hidden, intermediate, width=2, copies=1, active=1):
    yield linear("gate_up", tokens, hidden, 2*intermediate, width, copies, active)
    yield Op("silu_mul", elementwise(tokens*intermediate, inputs=2))
    yield linear("down", tokens, intermediate, hidden, width, copies, active)


def moe(m, p, tokens, width, routing="maximum"):
    yield linear("router", tokens, m.hidden, m.experts, width)
    yield Op("route_topk", topk(tokens, m.experts, m.top))
    routed = tokens*m.top
    exchange = collective("all_to_all", routed*m.hidden*2, p.ep)
    yield Op("dispatch", exchange)
    local = m.experts//p.ep
    active = expert_coverage(m.experts, m.top, tokens*p.ep)[routing]/p.ep
    yield from swiglu(routed, m.hidden, m.expert_dim//p.tp, width, local, active)
    yield Op("combine", exchange)
    yield Op("weighted_sum", elementwise(tokens*m.hidden, inputs=m.top))
    if m.shared_dim:
        yield from swiglu(tokens, m.hidden, m.shared_dim//p.tp, width)
        yield Op("shared_add", elementwise(tokens*m.hidden, inputs=2))


def dsa(m, batch, queries, length, width, kv):
    """Replicated indexer. Score all positions before sparse selection."""
    t = batch*queries
    yield linear("index_query", t, m.q_rank or m.hidden, m.index_heads*m.index_dim, width)
    yield linear("index_key", t, m.hidden, m.index_dim, width)
    yield linear("index_weight", t, m.hidden, m.index_heads, width)
    traffic = (2*t*m.index_heads + kv*batch*length)*m.index_dim + 4*t*length
    yield Op("index_score", Work(2*t*length*m.index_heads*m.index_dim, traffic))
    yield Op("index_topk", topk(t, length, min(length, m.index_top), width=4))


def mla(m, p, seq, decode, width, kv):
    """Reconstruct K/V for prefill, absorb the up projections during decode."""
    b, heads = p.batch, m.heads//p.tp
    q = 1 if decode else seq
    t, r, d = b*q, m.latent, m.nope+m.rope
    if m.q_rank:
        yield linear("q_down", t, m.hidden, m.q_rank, width)
    yield linear("q_up", t, m.q_rank or m.hidden, heads*d, width)
    yield linear("kv_down", t, m.hidden, r+m.rope, width)
    length = seq-1 if decode else seq
    if m.index_top:
        yield from dsa(m, b, q, length, width, kv)
    limit = min(length, m.index_top or length)
    yield Op("cache_store", Work(hbm_bytes=t*(r+m.rope+m.index_dim)*kv))
    if decode:
        yield linear("absorb_q", t*heads, m.nope, r, width, heads, heads)
        flops = 2*b*heads*limit*(2*r+m.rope)
        traffic = b*limit*(r+m.rope)*kv + 2*b*heads*(2*r+m.rope)
        yield Op("mla_decode", Work(flops, traffic))
        yield linear("expand_v", t*heads, r, m.value, width, heads, heads)
    else:
        yield linear("kv_up", t, r, heads*(m.nope+m.value), width)
        pairs = limit*(limit+1)//2 + (seq-limit)*limit
        yield Op("mla_prefill", Work(2*b*heads*pairs*(d+m.value),
                                      4*t*heads*(d+m.value)))
    yield linear("out", t, heads*m.value, m.hidden, width)


def kv_heads(m, p):
    return max(1, m.kv_heads//p.tp)


def layer(m, p, routed, seq, decode, width, kv, routing="maximum"):
    t = p.batch if decode else p.batch*seq
    sync = collective("all_reduce", 2*t*m.hidden, p.tp)
    norm = Op("add_norm", elementwise(t*m.hidden, inputs=2), m.hidden)
    yield norm
    if m.latent:
        yield from mla(m, p, seq, decode, width, kv)
    else:
        h, g = m.heads//p.tp, kv_heads(m, p)
        yield linear("qkv", t, m.hidden, (h+2*g)*m.dim, width)
        yield Op("attention", attention(p.batch, seq, h, g, m.dim,
                                       "decode" if decode else "prefill", kv, m.window or None))
        if decode:
            yield Op("cache_store", Work(hbm_bytes=2*t*g*m.dim*kv))
        yield linear("out", t, h*m.dim, m.hidden, width)
    yield Op("attention_reduce", sync)
    yield norm
    if routed:
        yield from moe(m, p, t, width, routing)
    else:
        yield from swiglu(t, m.hidden, m.intermediate//p.tp, width)
    yield Op("ffn_reduce", sync)
