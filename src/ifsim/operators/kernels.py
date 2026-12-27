"""Per-rank work models. Widths are bytes per element."""
from ifsim.hardware.core import Work, dimensions, positive
from ifsim.operators.hybrid_kernels import (  # noqa: F401 - public kernel re-exports
    rmsnorm,
    l2norm,
    fused_add_rmsnorm,
    gated_rmsnorm,
    activation,
    silu_and_mul,
    sigmoid_and_mul,
    softmax,
    rope,
    fused_qk_norm_rope,
    causal_conv1d,
    gdn_gate,
    recurrent_gated_delta_rule,
    chunk_gated_delta_rule,
)


def gemm(m: int, n: int, k: int, width=2) -> Work:
    """A[m,k] @ B[k,n], uniform storage width."""
    dimensions(m=m, n=n, k=k)
    positive(width=width)
    return Work(2*m*n*k, width*(m*k + k*n + m*n))


def bmm(batch: int, m: int, n: int, k: int, width=2) -> Work:
    """Independent matrices, without broadcast."""
    dimensions(batch=batch)
    one = gemm(m, n, k, width)
    return Work(batch*one.flops, batch*one.hbm_bytes)


def grouped_gemm(rows, n: int, k: int, width=2) -> Work:
    """One local projection per active expert. Zero-row groups are skipped."""
    dimensions(n=n, k=k)
    positive(width=width)
    rows = tuple(rows)
    if not rows or any(type(r) is not int or r < 0 for r in rows):
        raise ValueError("provide non-negative integer row counts")
    tokens = sum(rows)
    active = sum(r > 0 for r in rows)
    return Work(2*tokens*n*k, width*(tokens*(k+n) + active*k*n))


def memory_op(read: int, write: int = 0) -> Work:
    """Payload in bytes."""
    if any(type(x) is not int or x < 0 for x in (read, write)):
        raise ValueError("byte counts must be non-negative integers")
    return Work(hbm_bytes=read + write)


def elementwise(elements: int, inputs=1, outputs=1, width=2, *, ops=0) -> Work:
    """Streaming read/write bound for equally sized tensors."""
    dimensions(elements=elements, inputs=inputs, outputs=outputs)
    positive(width=width)
    return Work(elements*ops, elements*(inputs+outputs)*width, scalar=bool(ops))


def reduction(rows: int, cols: int, width=2, *, kind="sum") -> Work:
    """Sum each row, keeping partial sums on chip."""
    dimensions(rows=rows, cols=cols)
    positive(width=width)
    if kind not in ("max", "sum", "sum_squares"):
        raise ValueError("invalid reduction")
    n = rows*(cols-1)
    if kind == "max":
        return Work(0, rows*(cols+1)*width, scalar=True, special=(("compare", n),))
    return Work(n + (rows*cols if kind == "sum_squares" else 0), rows*(cols+1)*width, scalar=True)


def embedding(tokens: int, hidden: int, width=2, *, unique=None, index_width=0,
              output_width=0) -> Work:
    """Lookup reads only, following AISim."""
    dimensions(tokens=tokens, hidden=hidden)
    positive(width=width)
    rows = tokens if unique is None else unique
    dimensions(unique=rows)
    if rows > tokens or min(index_width, output_width) < 0:
        raise ValueError("invalid embedding traffic")
    return Work(hbm_bytes=rows*hidden*width + tokens*(index_width+hidden*output_width))


def quantization(m: int, k: int, stage="scale_matrix") -> Work:
    """AISim scale kernels, fixed byte conventions."""
    dimensions(m=m, k=k)
    factors = {"compute_scale": 2, "scale_matrix": 3}
    if stage not in factors:
        raise ValueError(f"stage must be one of {tuple(factors)}")
    return Work(hbm_bytes=factors[stage]*m*k)


def attention(batch: int, seq: int, heads: int, kv_heads: int, dim: int,
              phase="prefill", kv_width=2, window=None, *, prefix=0) -> Work:
    """Prefill seq counts new positions. Decode seq includes the current token."""
    if type(prefix) is not int or prefix < 0 or (prefix and phase != "prefill"):
        raise ValueError("prefix requires prefill and nonnegative length")
    dimensions(batch=batch, seq=seq, heads=heads, kv_heads=kv_heads, dim=dim)
    positive(kv_width=kv_width)
    if heads % kv_heads:
        raise ValueError("heads must be divisible by kv_heads")
    if window is not None:
        dimensions(window=window)
    if phase == "prefill":
        def triangle(n):
            span = min(n, window or n)
            return span*(span+1)//2 + (n-span)*span
        pairs = triangle(prefix+seq)-triangle(prefix)
        queries = seq
        kv_rows = seq + (min(prefix, window-1) if window else prefix)
    elif phase == "decode":
        queries = 1
        pairs = min(seq, window or seq)
        kv_rows = pairs-1  # current K/V are already on chip
    else:
        raise ValueError("phase must be prefill or decode")
    flops = 4*batch*heads*dim*pairs
    traffic = batch*dim*(4*heads*queries + 2*kv_heads*kv_rows*kv_width)
    return Work(flops, traffic)


def topk(rows: int, cols: int, k: int, width=2, index_width=4, *, algorithm="traffic") -> Work:
    """Single input pass and materialized values plus indices, traffic only."""
    dimensions(rows=rows, cols=cols, k=k, index_width=index_width)
    positive(width=width)
    if k > cols:
        raise ValueError("k cannot exceed cols")
    if algorithm not in ("traffic", "repeated_max"):
        raise ValueError("unknown topk algorithm")
    comparisons = rows*k*(2*cols-k-1)//2
    return Work(hbm_bytes=rows*(cols*width + k*(width+index_width)),
                special=(("compare", comparisons),) if algorithm == "repeated_max" else ())


def collective(kind: str, size: int, ranks: int) -> Work:
    """Per-rank traffic for a balanced collective, size in bytes."""
    dimensions(size=size, ranks=ranks)
    factors = {"all_reduce": 2, "all_gather": 1, "reduce_scatter": 1, "all_to_all": 1}
    if kind not in factors:
        raise ValueError(f"kind must be one of {tuple(factors)}")
    return Work(link_bytes=factors[kind]*size*(ranks-1)/ranks)


def p2p(size: int) -> Work:
    """One unidirectional transfer in bytes."""
    dimensions(size=size)
    return Work(link_bytes=size)
