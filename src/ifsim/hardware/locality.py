"""Kernel-chain LRU and optional adjacent producer-consumer fusion."""

from collections import Counter, OrderedDict

from ifsim.hardware.core import dimensions, positive
from ifsim.execution_engine.accounting import charge, device


def trace(
    o,
    kernels,
    l2_bytes=0,
    buffers=1,
    smem_bytes=0,
    fuse=(),
    l2_gbs=None,
    phase="prefill",
    cache=None,
    dirty=None,
    writeback=False,
):
    dimensions(buffers=buffers)
    if min(l2_bytes, smem_bytes) < 0 or phase not in ("prefill", "decode"):
        raise ValueError("invalid capacity or phase")
    bw = device(o).bandwidth * 1e6
    local = (l2_gbs or device(o).bandwidth) * 1e6
    positive(l2=local)
    reads = Counter(t for k in kernels for t in k.get("reads", {}))
    seen = set()
    cache = OrderedDict() if cache is None else cache
    dirty = set() if dirty is None else dirty
    occupied = sum(cache.values())
    rows = []
    total = 0
    for i, k in enumerate(kernels):
        tiles = k.get("tiles", 1)
        dimensions(tiles=tiles)
        if buffers * k.get("tile_bytes", 0) > smem_bytes:
            from ifsim.serving.schedule import Incompatible

            raise Incompatible("staging exceeds shared memory")
        read = write = hit = saved = flushed = 0
        for group in ("reads", "writes"):
            for key, size in k.get(group, {}).items():
                dimensions(size=size)
                if key in fuse:
                    if group == "writes":
                        if (
                            key in seen
                            or reads[key] != 1
                            or i + 1 >= len(kernels)
                            or kernels[i + 1].get("reads", {}).get(key) != size
                        ):
                            raise ValueError("fusion needs a unique adjacent consumer")
                        seen.add(key)
                    elif key not in seen:
                        raise ValueError("read before fused producer")
                    saved += size
                    continue
                previous = cache.pop(key, 0)
                occupied -= previous
                if previous and previous!=size and key in dirty:
                    flushed += previous
                    dirty.remove(key)
                if group == "reads":
                    if previous == size:
                        hit += size
                    else:
                        read += size
                elif writeback and size<=l2_bytes:
                    dirty.add(key)
                else:
                    write += size
                if size <= l2_bytes:
                    while occupied + size > l2_bytes:
                        old, amount = cache.popitem(last=False)
                        occupied -= amount
                        if old in dirty:
                            flushed += amount
                            dirty.remove(old)
                    cache[key] = size
                    occupied += size
        write += flushed
        spill = 2 * k.get("spill_bytes", 0)
        compute = k.get("compute_ms", 0)
        if min(spill, compute) < 0:
            raise ValueError("negative kernel demand")
        io = max((read + write + spill) / bw, hit / local)
        time = compute + io
        if buffers > 1:
            time -= min(compute, io) * (tiles - 1) / tiles
        total += time
        rows.append(
            {
                "hbm_bytes": read + write + spill,
                "hit_bytes": hit,
                "writeback_bytes": flushed,
                "fused_bytes": saved,
                "spill_bytes": spill,
                "ms": time,
            }
        )
    if set(fuse) != seen:
        raise ValueError("unknown fusion")
    return rows,total


def apply(r,m,o,kernels,l2_bytes=0,buffers=1,smem_bytes=0,fuse=(),l2_gbs=None,phase="prefill",replace_ops=()):
    rows,total=trace(o,kernels,l2_bytes,buffers,smem_bytes,fuse,l2_gbs,phase)
    ledger = getattr(r, phase + "_ms")
    if not set(replace_ops) <= ledger.keys():
        raise ValueError("unknown phase entry")
    delta = total - sum(ledger[k] for k in set(replace_ops))
    return charge(
        r,
        o,
        "locality",
        {"kernels": rows, "ms": total},
        **{"pre" if phase == "prefill" else "dec": delta},
    )
