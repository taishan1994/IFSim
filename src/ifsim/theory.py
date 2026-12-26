"""Analytic scenarios. All rates in SI units, times in seconds unless named otherwise."""
from dataclasses import dataclass
from math import ceil, expm1, log1p, isfinite

from .core import dimensions, positive


def overlap(times, fraction=1):
    """Interpolate between serialized and fully concurrent resource times."""
    times = tuple(times)
    if not times or any(not isfinite(t) or t < 0 for t in times) or not 0 <= fraction <= 1:
        raise ValueError("provide non-negative times and an overlap fraction in [0,1]")
    return (1-fraction)*sum(times) + fraction*max(times)


def roofline(work, hw, *, l2=None, shared=None, fraction=1):
    """Optional levels are pairs of traffic bytes and bandwidth in bytes/s."""
    r = work.on(hw)
    times = {"compute": r.compute_s, "hbm": r.memory_s, "link": r.link_s}
    for name, level in (("l2", l2), ("shared", shared)):
        if level is not None:
            traffic, rate = level
            positive(rate=rate)
            times[name] = traffic/rate
    return dict(resource_s=times, full_s=overlap(times.values()),
                serial_s=overlap(times.values(), 0), scenario_s=overlap(times.values(), fraction),
                dominant=max(times, key=times.get) if any(times.values()) else "idle")


def tiling(m, n, k, *, tile, sms, resident=1, groups=1):
    dimensions(m=m, n=n, k=k, sms=sms, resident=resident, groups=groups)
    x, y, z = tile
    dimensions(x=x, y=y, z=z)
    blocks = groups*ceil(m/(groups*x))*ceil(n/y)
    waves = ceil(blocks/(sms*resident))
    return dict(blocks=blocks, waves=waves, wave_fill=blocks/(waves*sms*resident),
                tile_fill=m*n*k/(blocks*x*y*ceil(k/z)*z))


def critical_rows(n, k, hw, weight=2, activation=2):
    """Continuous GEMM crossover. None means no finite compute-bound region."""
    dimensions(n=n, k=k)
    positive(weight=weight, activation=activation)
    ridge = hw.tensor/hw.hbm
    denom = 2*n*k - ridge*activation*(n+k)
    return ridge*weight*n*k/denom if denom > 0 else None


def expert_coverage(experts, top, tokens):
    dimensions(experts=experts, top=top, tokens=tokens)
    if top > experts:
        raise ValueError("top exceeds experts")
    mean = experts if top == experts else -experts*expm1(tokens*log1p(-top/experts))
    return dict(minimum=top, uniform=mean, maximum=min(experts, top*tokens))


def pages(lengths, block, row_bytes, prefix=0):
    """Only full blocks of one common prefix are shared."""
    lengths = tuple(lengths)
    dimensions(block=block)
    positive(row_bytes=row_bytes)
    if not lengths or type(prefix) is not int or prefix < 0:
        raise ValueError("provide lengths and a nonnegative prefix")
    for length in lengths:
        dimensions(length=length)
        if prefix > length:
            raise ValueError("prefix exceeds a request")
    saved = (len(lengths)-1)*(prefix//block)
    allocated = sum(ceil(n/block) for n in lengths)-saved
    padding = (allocated+saved)*block-sum(lengths)
    return dict(blocks=allocated, allocated_bytes=allocated*block*row_bytes,
                saved_bytes=saved*block*row_bytes, padding_bytes=padding*row_bytes,
                fragmentation=padding/(allocated*block))


def pipeline(stage_s, microbatches):
    """Forward-only deterministic flow shop with identical microbatches."""
    stages = tuple(stage_s)
    dimensions(microbatches=microbatches, stages=len(stages))
    for t in stages:
        positive(stage_s=t)
    total = sum(stages)+(microbatches-1)*max(stages)
    return dict(seconds=total, idle_fraction=1-microbatches*sum(stages)/(len(stages)*total))


def disaggregated(prefill_s, decode_s, kv_bytes, bandwidth, *, prefill_workers=1,
                  decode_workers=1, startup_s=0):
    """One request per worker, one shared transfer queue."""
    dimensions(prefill_workers=prefill_workers, decode_workers=decode_workers)
    positive(prefill_s=prefill_s, decode_s=decode_s, kv_bytes=kv_bytes, bandwidth=bandwidth)
    if not isfinite(startup_s) or startup_s < 0:
        raise ValueError("invalid startup")
    transfer = startup_s+kv_bytes/bandwidth
    rates = dict(prefill=prefill_workers/prefill_s, transfer=1/transfer,
                 decode=decode_workers/decode_s)
    return dict(transfer_s=transfer, request_s=prefill_s+transfer+decode_s,
                requests_per_s=min(rates.values()), dominant=min(rates, key=rates.get))


def speculative(k, acceptance, draft_s, verify_s, baseline_s, extra_s=0):
    dimensions(k=k)
    positive(draft_s=draft_s, verify_s=verify_s, baseline_s=baseline_s)
    if not 0 <= acceptance <= 1 or not isfinite(extra_s) or extra_s < 0:
        raise ValueError("invalid acceptance or overhead")
    length = (k+1 if acceptance == 1 else
              (1-acceptance**(k+1))/(1-acceptance))
    return dict(expected_tokens=length, speedup=length*baseline_s/(k*draft_s+verify_s+extra_s))


@dataclass(frozen=True)
class Topology:
    """TP-first or CP-first local groups, then EP, PP and DP."""
    per_node: int
    node_gbs: float
    gpu_gbs: float
    rank_order: str = "tp_first"

    def strides(self, plan):
        return (1, plan.tp) if self.rank_order == "tp_first" else (plan.prefill_ranks, 1)

    def __post_init__(self):
        if self.rank_order not in ("tp_first", "cp_first"):
            raise ValueError("rank_order must be tp_first or cp_first")
        dimensions(per_node=self.per_node)
        positive(node_gbs=self.node_gbs, gpu_gbs=self.gpu_gbs)

    def traffic(self, plan, name, volume, count):
        """Split the existing per-rank collective traffic into serial fabric legs."""
        if not volume or not count:
            return 0, 0
        tp_stride, cp_stride = self.strides(plan)
        g = self.per_node
        if name in ("cp_ring_kv", "gdn_handoff", "gdn_broadcast"):
            # Synchronous steps wait for the slowest edge, including ring wrap.
            amount = volume*count
            return (0, amount) if cp_stride*plan.prefill_ranks > g else (amount, 0)
        if name == "pipeline":
            # Count crossings of contiguous stage boundaries within a DP replica.
            span = plan.tp*plan.prefill_ranks*plan.ep
            cross = min(count, (plan.pp*span-1)//g)
            return volume*(count-cross), volume*cross
        if name in ("ulysses_qkv", "ulysses_out", "pcp_cache_gather"):
            copies = name == "pcp_cache_gather"
            ranks = plan.pcp if copies else plan.prefill_ranks
            stride = cp_stride*(plan.cp if copies else 1)
            local = min(ranks, max(1, g//stride))
            remote = (ranks-local)/(ranks-1)
        elif name in ("dispatch", "combine"):
            ranks = plan.ep
            local = min(ranks, max(1, g//(plan.tp*plan.prefill_ranks)))
            remote = (ranks-local)/(ranks-1)
        else:
            ranks, stride = plan.tp, tp_stride
            if name == "pcp_output_gather":
                ranks, stride = plan.pcp, cp_stride*plan.cp
            elif name == "cp_output_gather":
                ranks, stride = plan.prefill_ranks, cp_stride
            elif name in ("dcp_query_gather", "dcp_history_gather", "dcp_partial_gather", "dcp_topk_gather"):
                ranks = plan.dcp
            elif name in ("cp_partial_gather", "cp_topk_gather"):
                ranks, stride = plan.cp, cp_stride
            local = min(max(1, g//stride), ranks)
            remote = (ranks-local)/(local*(ranks-1))
        return volume*count*(1-remote), volume*count*remote

    def network_rate(self, plan):
        return min(self.gpu_gbs, self.node_gbs/min(self.per_node, plan.tp*plan.prefill_ranks*plan.ep))*1e9
