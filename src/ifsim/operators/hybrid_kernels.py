"""Per-rank logical work. Special functions are counted separately from FLOPs."""
from ifsim.hardware.core import Work, dimensions, positive


def _row(rows, cols, width):
    dimensions(rows=rows, cols=cols)
    positive(width=width)
    return rows * cols


def rmsnorm(rows, cols, width=2):
    """Pre-folded scale, cached gamma, FP32 row statistics."""
    n = _row(rows, cols, width)
    return Work(4*n+rows, 2*n*width, scalar=True, special=(("rsqrt", rows),))


def l2norm(rows, cols, width=2):
    n = _row(rows, cols, width)
    return Work(3*n, 2*n*width, scalar=True, special=(("rsqrt", rows),))


def fused_add_rmsnorm(rows, cols, width=2, keep_residual=True):
    n = _row(rows, cols, width)
    return Work(5*n+rows, (4 if keep_residual else 3)*n*width,
                scalar=True, special=(("rsqrt", rows),))


def gated_rmsnorm(rows, cols, width=2):
    n = _row(rows, cols, width)
    return Work(6*n+rows, 3*n*width, scalar=True,
                special=(("rsqrt", rows), ("sigmoid", n)))


def activation(elements, kind="silu", width=2):
    _row(1, elements, width)
    if kind not in ("silu", "sigmoid", "gelu", "softplus"):
        raise ValueError("unknown activation")
    name = "sigmoid" if kind == "silu" else kind
    return Work(elements if kind == "silu" else 0, 2*elements*width,
                scalar=True, special=((name, elements),))


def silu_and_mul(elements, width=2):
    _row(1, elements, width)
    return Work(2*elements, 3*elements*width, scalar=True, special=(("sigmoid", elements),))


def sigmoid_and_mul(elements, width=2):
    _row(1, elements, width)
    return Work(elements, 3*elements*width, scalar=True, special=(("sigmoid", elements),))


def softmax(rows, cols, width=2):
    n = _row(rows, cols, width)
    return Work(3*n-rows, 2*n*width, scalar=True,
                special=(("exp", n), ("compare", n-rows), ("reciprocal", rows)))


def rope(tokens, heads, dim, rotary_dim=None, width=2, *, copy_tail=False, table=True):
    """heads includes Q and K. One shared sin/cos pair per rotated pair per token."""
    r = dim if rotary_dim is None else rotary_dim
    dimensions(tokens=tokens, heads=heads, dim=dim, rotary_dim=r)
    positive(width=width)
    if r > dim or r % 2:
        raise ValueError("rotary_dim must be even and <= dim")
    traffic = 2*heads*(dim if copy_tail else r) + (r if table else 0)
    return Work(3*tokens*heads*r, tokens*width*traffic, scalar=True)


def fused_qk_norm_rope(tokens, heads, dim, rotary_dim=None, width=2, *, table=True):
    rot = rope(tokens, heads, dim, rotary_dim, width, copy_tail=True, table=table)
    norm = rmsnorm(tokens*heads, dim, width)
    return Work(rot.flops+norm.flops, rot.hbm_bytes, scalar=True, special=norm.special)


def causal_conv1d(batch, seq, channels, kernel, width=2, *, decode=False,
                  slots=None, silu=True):
    """Depthwise convolution with one final state store and optional initial read."""
    slots = kernel if slots is None else slots
    dimensions(batch=batch, seq=seq, channels=channels, kernel=kernel)
    positive(width=width)
    if type(slots) is not int or slots < kernel-1 or (decode and seq != 1):
        raise ValueError("need at least kernel-1 slots and one token for decode")
    state = batch*channels*slots*width
    n = batch*seq*channels
    return Work(2*n*kernel + (n if silu else 0),
                (2*n+channels*kernel)*width + (2 if decode else 1)*state,
                scalar=True, special=(("sigmoid", n),) if silu else (), state_bytes=state)


def gdn_gate(tokens, heads, width=2):
    """Beta and log decay. Precompute -exp(A_log), cache channel constants."""
    n = _row(tokens, heads, width)
    return Work(2*n, n*(2*width+8), scalar=True, special=(("sigmoid", n), ("softplus", n)))


def _delta(batch, seq, heads, key, value, width, state_width, key_heads):
    g = heads if key_heads is None else key_heads
    dimensions(batch=batch, seq=seq, heads=heads, key=key, value=value, key_heads=g)
    positive(width=width, state_width=state_width)
    if heads % g:
        raise ValueError("value heads must be divisible by key heads")
    io = batch*seq*(2*(g*key+heads*value)*width + 8*heads)
    return io, batch*heads*key*value*state_width


def recurrent_gated_delta_rule(batch, heads, key, value, width=2, *,
                               state_width=4, key_heads=None):
    io, state = _delta(batch, 1, heads, key, value, width, state_width, key_heads)
    return Work(7*batch*heads*key*value, io+2*state, scalar=True,
                special=(("exp", batch*heads),), state_bytes=state)


def chunk_gated_delta_rule(batch, seq, heads, key, value, chunk=64, width=2, *,
                           state_width=4, key_heads=None, initial=False):
    """Padded dense chunk products + two unit lower triangular solves."""
    dimensions(chunk=chunk)
    io, state = _delta(batch, seq, heads, key, value, width, state_width, key_heads)
    chunks = (seq+chunk-1)//chunk
    c = chunk
    intra = 4*c*c*key + 2*c*c*value
    solves = c*(c-1)*(key+value)
    inter = 6*c*key*value
    return Work(batch*heads*chunks*(intra+solves+inter), io+state*(1+int(initial)),
                state_bytes=state)
