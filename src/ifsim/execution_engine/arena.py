"""Deterministic non-compacting first-fit arenas with async release."""

from collections import Counter, defaultdict
from math import ceil, isfinite
from ifsim.hardware.device import DEVICES
from ifsim.hardware.core import dimensions


def arena(
    result,
    model,
    options,
    reports,
    *,
    allocations,
    capacity=None,
    page=256,
    include_base=True,
    align_offsets=False,
):
    dimensions(page=page)
    if capacity is None:
        capacity = round(options.get("device", DEVICES["h100"]).gib * 2**30)
    dimensions(capacity=capacity)
    events = reports.get("events", {}).get("events", {})
    timelines = defaultdict(list)
    sizes = {}

    def time(v, edge):
        t = events[v][edge + "_ms"] if isinstance(v, str) else v
        if not isfinite(t) or t < 0:
            raise ValueError("invalid lifetime")
        return t

    for i, a in enumerate(allocations):
        gpu = a.get("gpu", 0)
        if type(gpu) is not int or not 0 <= gpu < result.plan.cards:
            raise ValueError("GPU index")
        n = a["bytes"]
        unit = a.get("page", page)
        dimensions(size=n, page=unit)
        key = a.get("storage", i)
        pair = (n, ceil(n / unit) * unit)
        if sizes.setdefault((gpu, key), pair) != pair:
            raise ValueError("alias size mismatch")
        start, end = (
            time(a["start"], "start"),
            time(a["end"], "end") + a.get("delay_ms", 0),
        )
        if end <= start or not isfinite(end) or a.get("delay_ms", 0) < 0:
            raise ValueError("release")
        timelines[gpu].extend([(start, 1, i, key), (end, -1, i, key)])
    output = []
    for gpu in range(result.plan.cards):
        stage = (
            gpu // (result.plan.tp * result.plan.prefill_ranks * result.plan.ep)
        ) % result.plan.pp
        base = 0
        if include_base:
            if not hasattr(result, "stages"):
                raise ValueError(
                    "dynamic traces require explicit allocations and include_base=False"
                )
            base = ceil(result.stages[stage].total)
        extent = peak = base
        oom = (
            dict(time=0, storage="base", shortfall=base - capacity)
            if peak > capacity
            else None
        )
        live = {}
        refs = Counter()
        trace = []
        for t, sign, i, k in sorted(timelines[gpu]):
            if oom:
                break
            refs[k] += sign
            if sign < 0:
                if not refs[k]:
                    del live[k]
            elif refs[k] == 1:
                pos = base
                gaps = []
                for start, end, _ in sorted(live.values()) + [(capacity, capacity, 0)]:
                    if start > pos:
                        left = pos
                        if align_offsets:
                            unit = allocations[i].get("page", page)
                            left = ((pos + unit - 1) // unit) * unit
                        if left < start:
                            gaps.append((left, start - left))
                    pos = end
                raw, size = sizes[gpu, k]
                hole = next((x for x, v in gaps if v >= size), None)
                if hole is None:
                    largest = max((v for _, v in gaps), default=0)
                    free = sum(v for _, v in gaps)
                    oom = dict(
                        time=t,
                        storage=k,
                        allocation=i,
                        free=free,
                        largest=largest,
                        fragmentation=free >= size,
                        shortfall=size - largest,
                    )
                    break
                live[k] = (hole, hole + size, raw)
                extent = max(extent, hole + size)
            used = base + sum(b - a for a, b, _ in live.values())
            peak = max(peak, used)
            pos, largest = base, 0
            for a0, b0, _ in sorted(live.values()) + [(capacity, capacity, 0)]:
                largest = max(largest, a0 - pos)
                pos = b0
            trace.append(
                dict(
                    time=t,
                    storage=k,
                    used=used,
                    refcount=refs[k],
                    delta=sign,
                    offset=live[k][0] if k in live else None,
                    reserved=extent,
                    free=capacity-used,
                    largest=largest,
                    external=capacity-used-largest,
                    waste=sum(b - a - n for a, b, n in live.values()),
                )
            )
        output.append(
            dict(gpu=gpu, peak=peak, base=base, extent=extent, oom=oom, trace=trace)
        )
    return dict(gpus=output, fits=not any(x["oom"] for x in output))
