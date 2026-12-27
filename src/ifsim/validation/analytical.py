"""Analytic scenarios. All rates in SI units, times in seconds unless named otherwise."""
from math import ceil, isfinite

from ..hardware.core import dimensions, positive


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
