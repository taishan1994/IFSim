"""Analytic scenarios. All rates in SI units, times in seconds unless named otherwise."""
from math import ceil, isfinite

from ..hardware.core import dimensions, positive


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
