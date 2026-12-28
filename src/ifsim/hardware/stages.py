"""Finite-buffer event recurrence for the GEMM K loop. All times are ms."""

from math import ceil
from functools import lru_cache


def schedule(tiles, buffers, queue, latency=0., *, trace=False):
    """Inputs are load, conversion, on-chip movement, MMA and vector times."""
    if buffers < 1 or queue < 1:
        raise ValueError("positive buffering and queue depth required")
    slots = [0.] * buffers
    issued = [0.] * queue
    clocks = [0.] * 5
    ticks = []
    for i, item in enumerate(tiles):
        if len(item) != 5 or min(item) < 0:
            raise ValueError("invalid stage service")
        start = max(clocks[0], slots[i % buffers], issued[i % queue])
        clocks[0] = start + item[0]
        t = clocks[0] + latency
        issued[i % queue] = t
        marks = [start, t] if trace else None
        for j in range(1, 5):
            t = max(t, clocks[j]) + item[j]
            clocks[j] = t
            if trace:
                marks.append(t)
        slots[i % buffers] = t
        if trace:
            ticks.append(marks)
    return clocks[-1], ticks


def service(cfg, k, tk, buffers, load, conversion, onchip, tensor, vector, store, *, padded, trace=False):
    args=(cfg.loader_fraction,cfg.tail,cfg.queue_depth,cfg.latency_us,k,tk,buffers,
          load,conversion,onchip,tensor,vector,store,padded)
    if trace:
        return _run(*args,trace=True)
    return _elapsed(*args), []


@lru_cache(maxsize=8192)
def _elapsed(*args):
    return _run(*args,trace=False)[0]


def _run(loader,tail,queue,latency,k,tk,buffers,load,conversion,onchip,tensor,vector,store,padded,*,trace):
    n = ceil(k / tk)
    if loader is not None:
        load /= loader
        tensor /= 1 - loader

    def jobs():
        for i in range(n):
            frac = min(tk, k - i*tk) / k if tail == "actual" else 1/n
            yield load*frac, conversion*frac, onchip*frac, tensor*(1/n if padded else frac), vector*frac

    elapsed, ticks = schedule(jobs(), buffers, min(n, queue or buffers),
                              latency/1000, trace=trace)
    return elapsed + store, ticks


def quote(cfg, k, output, work, estimate):
    r = estimate["resource_us"]
    tile = estimate["tile"]
    store = r["hbm"] * min(1, output / estimate["hbm_bytes"])
    tensor = max(r["tensor"], work.flops/(cfg.issue_gops*1000) if cfg.issue_gops else 0)
    conversion = work.auxiliary_ops/(cfg.conversion_gops*1000) if cfg.conversion_gops else r["scalar"]
    elapsed, _ = service(cfg, k, tile["k"], tile["stages"], max(r["hbm"]-store, r["l2"])/1000,
                         conversion/1000, r["smem"]*cfg.bank_conflict/1000, tensor/1000,
                         r["sfu"]/1000, store/1000, padded=True)
    return elapsed * 1000 + estimate.get("cta", {}).get("delay_us", 0)
