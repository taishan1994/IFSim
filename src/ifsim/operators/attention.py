"""Analytical tiled causal attention. No CUDA or measured timing inputs."""
from dataclasses import dataclass
from math import ceil, isfinite

from ifsim.hardware.core import Work, dimensions
from ifsim.hardware.execution import Scenario, _cost
from ifsim.operators.sparse import FUSION_MODES, LAYOUTS, SORTS
from ifsim.serving.schedule import Incompatible

BACKENDS = ("ideal", "flash", "paged", "split_kv")


@dataclass(frozen=True)
class AttentionConfig:
    backend: str = "flash"
    q_tile: int = 64
    kv_tile: int = 64
    splits: int | None = None
    page_bytes: int = 4
    saturation_ctas: int | None = None
    dsa_layout: str = "scattered"
    dsa_fusion: int = 1
    dsa_sinks: int = 4
    dsa_sort: str = "presorted"
    dsa_transaction_bytes: int = 0
    dsa_gather_latency_ns: float = 0
    dsa_gather_parallelism: int = 1
    dsa_fusion_mode: str = "basic"
    dsa_barrier_ns: float = 0

    @property
    def gather_enabled(self):
        return bool(self.dsa_transaction_bytes or self.dsa_gather_latency_ns)

    @property
    def dsa_enabled(self):
        return (self.dsa_layout != "scattered" or self.dsa_fusion != 1 or self.dsa_sinks != 4
                or self.dsa_sort != "presorted" or self.gather_enabled or self.dsa_fusion_mode != "basic"
                or self.dsa_gather_parallelism != 1 or self.dsa_barrier_ns != 0)

    def __post_init__(self):
        if self.dsa_sort not in SORTS or self.dsa_fusion_mode not in FUSION_MODES:
            raise ValueError("unknown DSA sort or fusion mode")
        dimensions(dsa_gather_parallelism=self.dsa_gather_parallelism)
        unit = self.dsa_transaction_bytes
        if type(unit) is not int or unit < 0 or unit & (unit-1):
            raise ValueError("dsa_transaction_bytes must be zero or a power of two")
        for ns in (self.dsa_gather_latency_ns, self.dsa_barrier_ns):
            if type(ns) not in (int, float) or not isfinite(ns) or ns < 0:
                raise ValueError("DSA latency must be finite and nonnegative")
        if self.dsa_barrier_ns and self.dsa_fusion_mode == "basic":
            raise ValueError("dsa_barrier_ns requires streaming or materialized fusion")
        if self.dsa_layout not in LAYOUTS:
            raise ValueError("unknown DSA position layout")
        dimensions(dsa_fusion=self.dsa_fusion, dsa_sinks=self.dsa_sinks)
        if self.dsa_fusion > 1 and self.dsa_layout == "scattered":
            raise ValueError("fusion requires a concrete DSA position layout")
        if self.backend not in BACKENDS:
            raise ValueError("unknown attention backend")
        dimensions(q_tile=self.q_tile, kv_tile=self.kv_tile, page_bytes=self.page_bytes)
        if self.splits is not None:
            dimensions(kv_splits=self.splits)
            if self.backend != "split_kv":
                raise ValueError("kv_splits requires split_kv")
        if self.saturation_ctas is not None:
            dimensions(attention_saturation_ctas=self.saturation_ctas)

    @property
    def paged(self):
        return self.backend in ("paged", "split_kv")


@dataclass(frozen=True)
class AttentionCost:
    core: Work
    reduction: Work
    estimate: dict
    reduce_estimate: dict
    stats: dict

    @property
    def us(self):
        return self.estimate["us"] + self.reduce_estimate["us"]


def split_reduction(bh, splits, dim, *, normalize=True):
    scratch = bh*splits*(dim+2)*4 if splits > 1 else 0
    output = 2*bh*dim if normalize else 4*bh*(dim+2)
    # Each partial writes an FP32 numerator vector, max and denominator.
    # An intermediate merge keeps FP32 (max, sum, numerator) for the next level.
    reduce = Work()
    if scratch:
        reduce = Work(bh*((splits-1)+splits+(2*splits-1)*(dim+1)+dim*normalize),
                      scratch+output, scalar=True,
                      special=(("exp", bh*splits), ("reciprocal", bh*normalize)))
    return reduce


def local_splits(config, rows):
    """Partition local KV tiles, without launching empty partitions."""
    if config.backend != "split_kv":
        return 1
    return max(1, min(config.splits or 4, ceil(rows/config.kv_tile)))


def nested_workspace(bh, dim, shards, splits, dcp):
    # After local merge, reuse the temporary buffer for remote partials.
    partial = 4*bh*(dim+2)
    return partial*max(shards, splits+1 if splits > 1 else 0)+(2*bh*dim if dcp > 1 else 0)


def _floor_sum(n, k):
    """Sum floor(i/k) over 0 <= i < n, clipped at zero."""
    blocks, tail = divmod(max(0, n), k)
    return k*blocks*(blocks-1)//2 + tail*blocks


def attention_cost(batch, query, history, heads, kv_heads, dim, hw, *,
                   config=AttentionConfig(), decode=False, block=1, window=0,
                   kv_width=2, kv_group_size=None, profile=None, scenario=None):
    """One local attention group. Decode's current KV store is a separate planner op."""
    dimensions(batch=batch, query=query, heads=heads, kv_heads=kv_heads, dim=dim,
               block=block, kv_width=kv_width)
    if any(type(n) is not int or n < 0 for n in (history, window)):
        raise ValueError("history and window must be nonnegative integers")
    if heads % kv_heads or (decode and query != 1) or config.backend == "ideal":
        raise ValueError("expected tiled GQA with divisible heads and one row for decode")
    if kv_group_size is not None:
        dimensions(kv_group_size=kv_group_size)
        if kv_width != 1:
            raise ValueError("KV scales require one-byte KV elements")
    scenario = scenario or Scenario()
    end = history+query
    window = window or end
    qt, kt = (1 if decode else config.q_tile), config.kv_tile
    shared = 2*dim*(qt+2*kt)
    if profile and shared > min(profile.smem_per_cta, profile.smem_per_sm):
        raise Incompatible("attention tile exceeds shared memory per CTA")

    # Logical page spans use absolute token offsets. One lookup per touched
    # page per CTA, retained while traversing its adjacent KV tiles.
    def pages(lo, hi):
        return (hi-1)//block-lo//block+1 if hi > lo and config.paged else 0

    def triangle(n):
        w = min(n, window)
        return w*(w+1)//2+(n-w)*w

    pairs = triangle(end)-triangle(history)
    valid = min(end, window)
    splits = local_splits(config, valid) if decode else 1
    # Each range carries one query tile and its union of visible K positions.
    if decode:
        ranges = ((0, 1, end-valid+i*valid//splits, end-valid+(i+1)*valid//splits)
                  for i in range(splits))
    else:
        ranges = ((i, min(i+qt, query), max(0, history+i+1-window), history+min(i+qt, query))
                  for i in range(0, query, qt))
    tiles = updates = past_rows = new_rows = lookups = 0
    for start, stop, lo, hi in ranges:
        tiles += ceil((hi-lo)/kt)
        past_rows += max(0, min(history, hi)-lo)
        new_rows += max(0, hi-max(history, lo))
        lookups += pages(lo, min(hi, history))
        if decode:
            updates += ceil((hi-lo)/kt)
        else:
            # For row p, count tiles intersecting [max(0,p+1-window),p].
            a, b = history+start-lo, history+stop-lo
            updates += (b-a + _floor_sum(b, kt)-_floor_sum(a, kt)
                        - _floor_sum(b+1-window, kt)+_floor_sum(a+1-window, kt))

    bh = batch*heads
    bg = batch*kv_heads
    padded = bh*tiles*qt*kt
    merges = bh*(updates-query*splits)
    # Score scaling, comparisons, shifted sum, rescaling and output normalization.
    scalar = 4*bh*pairs + (dim+3)*merges + (bh*query*dim if splits == 1 else 0)
    special = (("exp", bh*pairs+merges), ("reciprocal", bh*query if splits == 1 else 0))
    scale = 2*ceil(dim/kv_group_size) if kv_group_size else 0
    kv_row = 2*(dim*kv_width+scale)
    hist = min(history, window-1)
    writes = 0 if decode else query
    current = 0 if decode else new_rows
    # Current prefill K/V arrive in BF16. Decode K/V are already on chip.
    compulsory = bg*(hist*kv_row + writes*4*dim)
    loads = bh*(past_rows*kv_row + current*4*dim)
    repeated = loads-compulsory
    page_reads = bh*lookups + batch*pages(history, end)
    page_traffic = config.page_bytes*page_reads
    scratch = bh*splits*(dim+2)*4 if splits > 1 else 0
    output = 2*bh*query*dim
    fixed = 2*bh*query*dim*splits + (scratch or output) + bg*writes*kv_row + page_traffic
    traffic = fixed+compulsory+(1-scenario.l2_reuse)*repeated
    l2 = fixed+loads
    smem = 2*bh*(2*query*dim*splits+4*dim*(past_rows+current))
    aux = (2*bh*past_rows+4*bg*writes)*2*dim if scale else 0
    core = Work(4*dim*padded, traffic, special=special, auxiliary_ops=aux)
    reduce = split_reduction(bh, splits, dim)
    ctas = bh*ceil(query/qt)*splits
    saturation = config.saturation_ctas or (profile.sms if profile else 1)
    parallel = min(1, ctas/saturation) if decode else 1
    estimate = _cost(core, hw, profile, scenario, core.flops, traffic, l2, smem,
                     scalar_ops=scalar, parallel=parallel)
    reduction = _cost(reduce, hw, profile, scenario, reduce.flops, reduce.hbm_bytes,
                      reduce.hbm_bytes, 0)
    stats = dict(backend=config.backend, decode=decode, batch=batch, query=query, history=history,
                 pairs=bh*pairs, padded_pairs=padded, kv_tiles=bh*tiles, online_updates=bh*updates,
                 scalar_ops=scalar, page_lookups=page_reads, page_bytes=page_traffic,
                 history_read_bytes=bg*hist*kv_row, kv_load_bytes=loads,
                 kv_scale_bytes=2*scale*(bg*(hist+writes)+(1-scenario.l2_reuse)*(bh*past_rows-bg*hist)),
                 splits=splits, workspace_bytes=scratch, shared_per_cta=shared,
                 ctas=ctas, parallel_fraction=parallel, core_us=estimate["us"],
                 reduction_us=reduction["us"])
    return AttentionCost(core, reduce, estimate, reduction, stats)
