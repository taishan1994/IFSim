"""Sector expansion and bounded reuse from the real ordered forward pass."""

from collections import OrderedDict, defaultdict
from dataclasses import replace
from functools import lru_cache
from math import ceil, gcd
from ifsim.operators.automatic import shared, payload


@lru_cache(maxsize=8192)
def footprint(rows, width, sector, offset, padding):
    """Closed-form contiguous span, or periodic sum of independently issued rows."""
    if not width:
        return 0
    if not padding:
        return sector * ceil((offset % sector + rows * width) / sector)
    pitch = width + padding
    period = sector // gcd(sector, pitch)
    return sector * sum(
        ((rows - i - 1) // period + 1)
        * ceil(((offset + i * pitch) % sector + width) / sector)
        for i in range(min(period, rows))
    )


class Cache:
    """Object-LRU, write-through, fully associative per PP rank."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.live = OrderedDict()
        self.total = 0

    def touch(self, key, amount):
        if amount <= 0:
            return 0
        hit = self.live.pop(key, 0)
        self.total -= hit
        while self.live and self.total + amount > self.capacity:
            self.total -= self.live.popitem(last=False)[1]
        if amount <= self.capacity:
            self.live[key] = amount
            self.total += amount
        return min(hit, amount)


def edge_bytes(left, right):
    pair = shared(left, right)
    if pair:
        return pair[1]
    if (
        left.layer == right.layer
        and left.detail.get("fusion") == "gate"
        and right.op.name in ("down", "expert_down")
        and right.demand
        and right.demand.input_bytes is None
    ):
        return payload(*right.op.shape[:2])
    return 0


def transfers(x, cfg):
    """Separate operand, weight and output tails. Opaque kernels use one range."""
    op = x.op
    d = x.demand
    line = cfg.sector

    def charge(n):
        return footprint(1, ceil(n), line, cfg.offset, 0)

    if not d.matrix or x.detail.get("fusion") in ("prologue", "conversion"):
        return charge(op.hbm), 0
    rows, k, n, copies, active = op.shape[:5]
    a = d.input_bytes if d.input_bytes is not None else 2 * rows * k
    c = 2 * rows * n
    b = d.logical - a - c
    if x.detail.get("fusion") == "gate":
        c /= 2
    remainder = op.hbm - a - b - c
    if min(a, b, c, remainder) < -1e-6:
        return charge(op.hbm), 0

    def matrix(size):
        if size % rows:
            return charge(size)
        return footprint(rows, int(size // rows), line, cfg.offset, cfg.row_padding)

    weight = sum(charge(p) for p in x.detail.get("weight_parts", (b,)))
    total = matrix(a) + weight + matrix(c) + charge(max(0, remainder))
    # Fractional expert coverage and absorption can change identity between calls.
    return total, weight if active == copies == 1 else 0


def price_traffic(steps, resources, cfg, stats, phase, view=None, access=None):
    line = cfg.sector
    profile = resources.profile
    rate = cfg.l2_gbs or (profile.l2_gbs if profile else None)
    l2_eff = resources.scenario.l2_efficiency if resources.scenario else 1
    caches = defaultdict(lambda: Cache(cfg.l2_bytes))
    entries = []
    for i, x in enumerate(steps):
        if not x.demand:
            continue
        volume, weights = transfers(x, cfg)
        if access:
            from ifsim.operators.access import resolve
            nxt = steps[i+1] if i+1 < len(steps) else None
            volume, weights = resolve(x, nxt, access, cfg, stats, volume, weights,
                                       steps[i-1] if i else None)
        if view and (x.demand.estimate or {}).get("expert_ids"):
            rows, k, n, *_ = x.op.shape
            a = x.demand.input_bytes if x.demand.input_bytes is not None else 2*rows*k
            weights = min(volume, ceil((x.demand.logical-a-2*rows*n)/line)*line)
        write = edge_bytes(x, steps[i + 1]) if i + 1 < len(steps) else 0
        if write > min(x.op.hbm, steps[i + 1].op.hbm if i + 1 < len(steps) else 0):
            write = 0
        entries.append((i, x, volume, weights, ceil(write / line) * line))
    stats.update(
        transaction_bytes=0, l2_hit_bytes=0, weight_hits=0, sector_extra_bytes=0
    )
    # A hypothetical preceding identical decode is local to this evaluation.
    warm = cfg.warm_weights and phase == "decode"
    if view:
        warm = cfg.state == "steady" and not any(k.startswith(view.prefix) for k in view.domain.devices)
    for prime in [True, False] if warm else [False]:
        pending = {}
        for i, x, volume, weight, write in entries:
            hit = whit = deferred = back = 0
            if view:
                read = min(pending.get(i, 0), volume - weight)
                write = min(write, max(0, volume - weight - read))
                hit, whit, deferred, back = view.access(x, i, volume, weight, read, write, prime)
                hit -= whit
                pending[i + 1] = write
                if not prime:
                    x.detail.update(deferred_bytes=deferred, writeback_bytes=back,
                                    read_bytes=volume-write, write_bytes=write)
                    stats.update(deferred_bytes=deferred, writeback_bytes=back,
                                 read_bytes=volume-write, write_bytes=write)
            elif cfg.l2_bytes:
                cache = caches[x.stage]
                read = min(pending.get(i, 0), volume - weight)
                if read:
                    hit = cache.touch(("edge", i), read)
                if weight:
                    whit = cache.touch(("weight", i), weight)
                write = min(write, max(0, volume - weight - read))
                cache.touch(("private", prime, i), volume - weight - read - write)
                if write:
                    cache.touch(("edge", i + 1), write)
                    pending[i + 1] = write
            if prime:
                continue
            bus = volume - hit - whit - deferred + back
            d = x.demand
            extra = volume - x.op.hbm
            if extra < -1e-6:
                raise ValueError("sector accounting lost bytes")
            stats.update(
                transaction_bytes=volume,
                sector_extra_bytes=extra,
                l2_hit_bytes=hit + whit,
                weight_hits=whit,
            )
            hbm = d.hbm * bus / x.op.hbm if x.op.hbm else 0
            other = d.other
            if rate:
                other = max(other, volume / (rate * 1e6 * l2_eff))
            x.demand = replace(d, hbm=hbm, other=other)
            ms = max(d.compute, hbm, other) + d.delay
            stats["transactions_delta_ms"] += ms - x.op.ms
            x.op = x.op._replace(ms=ms, hbm=bus)
            x.detail.update(sector_bytes=volume, l2_hit_bytes=hit + whit)
