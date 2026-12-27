"""Warp transaction coalescing with line-granular LRU."""

from collections import OrderedDict
from itertools import product
from math import ceil, floor
from .device import DEVICES
from .core import dimensions


def transactions(
    result,
    model,
    options,
    reports,
    *,
    accesses=None,
    line=128,
    warp=32,
    l2_bytes=0,
    hit_rate=None,
    flush=False,
):
    dimensions(line=line, warp=warp)
    if l2_bytes < 0 or hit_rate is not None and (l2_bytes or not 0 <= hit_rate <= 1):
        raise ValueError("choose capacity or fixed hit_rate")
    specs = reports.get("tensors", {}).get("specs", {})
    if accesses is None:
        if "tensors" not in reports:
            raise ValueError("provide tensors or accesses")
        accesses = []
        for k in reports["tensors"]["kernels"]:
            for field in ("inputs", "outputs"):
                accesses.extend(
                    dict(tensor=x, write=field == "outputs") for x in k.get(field, ())
                )
    cache = OrderedDict()
    dirty = set()
    limit = l2_bytes // line
    trace = []
    for a in accesses:
        name = a["tensor"]
        spec = specs.get(name, {})
        width = a.get("width", spec.get("logical", 0))
        if "width" not in a and spec:
            from .device import WIDTH

            width = {**WIDTH, "i32": 4, "u8": 1}[spec["dtype"]]
        if width <= 0 or a.get("offset", 0) < 0:
            raise ValueError("width and offset")
        offsets = a.get("indices")
        if offsets is None:
            if not spec:
                raise ValueError("provide tensor spec or indices")
            offsets = (
                sum(i * s for i, s in zip(idx, spec["stride"]))
                for idx in product(*(range(n) for n in spec["shape"]))
            )
        total = miss = wb = count = 0
        packet = {}

        def packets():
            for i, index in enumerate(offsets):
                if index < 0:
                    raise ValueError("negative index")
                first = a.get("offset", 0) + index * width
                for sector in range(floor(first / line), ceil((first + width) / line)):
                    packet[sector] = None
                if (i + 1) % warp == 0:
                    yield warp, tuple(packet)
                    packet.clear()
            if packet:
                yield (i + 1) % warp, tuple(packet)

        write = a.get("write", False)
        for n, lines in packets():
            count += n
            total += len(lines)
            for sector in lines:
                key = (spec.get("alias") or name, sector)
                if key in cache:
                    cache.move_to_end(key)
                else:
                    if not write:
                        miss += 1
                    cache[key] = None
                if write:
                    dirty.add(key)
                if len(cache) > limit:
                    victim, _ = cache.popitem(last=False)
                    if victim in dirty:
                        dirty.remove(victim)
                        wb += 1
        if hit_rate is not None and not write:
            miss = total * (1 - hit_rate)
        trace.append(
            dict(
                tensor=name,
                useful=count * width,
                transactions=total,
                l2_bytes=total * line,
                hbm_read=miss * line,
                hbm_write=wb * line,
            )
        )
    volume = (
        sum(t["hbm_read"] + t["hbm_write"] for t in trace) + len(dirty) * line * flush
    )
    return dict(
        trace=trace,
        hbm_bytes=volume,
        pending_bytes=0 if flush else len(dirty) * line,
        hbm_ms=volume / (options.get("device", DEVICES["h100"]).bandwidth * 1e6),
    )
