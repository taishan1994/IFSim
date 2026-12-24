"""Per-rank work models. Widths are bytes per element."""
from .core import Work, dimensions, positive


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


def elementwise(elements: int, inputs=1, outputs=1, width=2) -> Work:
    """Streaming read/write bound for equally sized tensors."""
    dimensions(elements=elements, inputs=inputs, outputs=outputs)
    positive(width=width)
    return Work(hbm_bytes=elements*(inputs+outputs)*width)


def reduction(rows: int, cols: int, width=2) -> Work:
    """Sum each row, keeping partial sums on chip."""
    dimensions(rows=rows, cols=cols)
    positive(width=width)
    return Work(rows*(cols-1), rows*(cols+1)*width, scalar=True)


def embedding(tokens: int, hidden: int, width=2) -> Work:
    """Lookup reads only, following AISim."""
    dimensions(tokens=tokens, hidden=hidden)
    positive(width=width)
    return Work(hbm_bytes=tokens*hidden*width)


def quantization(m: int, k: int, stage="scale_matrix") -> Work:
    """AISim scale kernels, fixed byte conventions."""
    dimensions(m=m, k=k)
    factors = {"compute_scale": 2, "scale_matrix": 3}
    if stage not in factors:
        raise ValueError(f"stage must be one of {tuple(factors)}")
    return Work(hbm_bytes=factors[stage]*m*k)


def attention(batch: int, seq: int, heads: int, kv_heads: int, dim: int,
              phase="prefill", kv_width=2, window=None) -> Work:
    """Causal attention core, no prefix. Decode seq includes the current token."""
    dimensions(batch=batch, seq=seq, heads=heads, kv_heads=kv_heads, dim=dim)
    positive(kv_width=kv_width)
    if heads % kv_heads:
        raise ValueError("heads must be divisible by kv_heads")
    if window is not None:
        dimensions(window=window)
    if phase == "prefill":
        span = min(seq, window or seq)
        pairs = span*(span+1)//2 + (seq-span)*span
        queries = kv_rows = seq
    elif phase == "decode":
        queries = 1
        pairs = min(seq, window or seq)
        kv_rows = pairs-1  # current K/V are already on chip
    else:
        raise ValueError("phase must be prefill or decode")
    flops = 4*batch*heads*dim*pairs
    traffic = batch*dim*(4*heads*queries + 2*kv_heads*kv_rows*kv_width)
    return Work(flops, traffic)


def topk(rows: int, cols: int, k: int, width=2, index_width=4) -> Work:
    """Single input pass and materialized values plus indices, traffic only."""
    dimensions(rows=rows, cols=cols, k=k, index_width=index_width)
    positive(width=width)
    if k > cols:
        raise ValueError("k cannot exceed cols")
    return Work(hbm_bytes=rows*(cols*width + k*(width+index_width)))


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
