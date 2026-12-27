"""Analytical position patterns. Intervals are absolute and half-open."""
from dataclasses import dataclass
from math import ceil

SORTS = ("presorted", "bitonic", "radix")
FUSION_MODES = ("basic", "streaming", "materialized")
LAYOUTS = ("scattered", "compact", "recent", "sink_recent", "striped")


def causal_count(history, query, limit):
    n = min(query, max(0, limit-history))
    return n*history+n*(n+1)//2+(query-n)*limit


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(b, out[-1][1])
        else:
            out.append((a, b))
    return out


def positions(end, window, k, layout, sinks):
    """Synthetic selected positions including the current token end-1."""
    start = max(0, end-window)
    k = min(k, end-start)
    if k == end-start or layout == "recent" or k == 1:
        return [(end-k, end)]
    if layout == "striped":
        # Up to four disjoint bands, evenly distributing both IDs and gaps.
        bands = min(k, 4)
        gap = end-start-k
        return [(start+i*k//bands+i*gap//(bands-1),
                 start+(i+1)*k//bands+i*gap//(bands-1)) for i in range(bands)]
    first = k-1 if layout == "compact" else min(sinks, k-1)
    return [(start, start+first), (end-k+first, end)] if first else [(end-k, end)]


def rank_slice(runs, a, b):
    """Absolute intervals for ranks [a,b) in a sorted position list."""
    offset = 0
    for left, right in runs:
        lo, hi = max(left, left+a-offset), min(right, left+b-offset)
        if lo < hi:
            yield lo, hi
        offset += right-left

def page_count(runs, a, b, block):
    pages = ((lo//block, (hi-1)//block+1) for lo, hi in rank_slice(runs, a, b))
    return sum(y-x for x, y in merge(pages))


def gather(runs, width, transaction, block=0):
    """Packed rows, aligned array/page bases. Each contiguous run issues independently."""
    segments = extra = 0
    unit = transaction or 1
    for lo, hi in runs:
        if block:
            first, last = lo//block, (hi-1)//block
            if first < last:
                full = last-first-1
                segments += 1+full
                extra += (1+full)*(-block*width % unit)+lo%block*width % unit
                lo = last*block
            lo, hi = lo%block, hi-(hi-1)//block*block
        segments += 1
        extra += lo*width % unit + (-hi*width % unit)
    return segments, extra


@dataclass
class GroupCosts:
    loaded: int = 0
    unique: int = 0
    tiles: int = 0
    updates: int = 0
    merge_ops: int = 0
    masks: int = 0
    max_tiles: int = 0
    segments: int = 0
    extra: int = 0
    unique_extra: int = 0
    mask_tests: int = 0



def local_runs(runs, owner, ranks):
    """Global intervals -> compact, owner-local half-open intervals."""
    return merge((left, right) for a, b in runs
                 if (left := (a+ranks-1-owner)//ranks) < (right := (b+ranks-1-owner)//ranks))


def sparse_groups(history, query, window, top, config, width, *, stride=1, owner=0, ranks=1):
    """Stream a sorted union per CTA, keeping only a KV tile and row masks."""
    group, tile = config.dsa_fusion, config.kv_tile
    result = GroupCosts()
    global_runs = []
    for start in range(0, query, group):
        lists = [local_runs(positions(history+1+i*stride, window, top, config.dsa_layout,
                                      config.dsa_sinks), owner, ranks)
                 for i in range(start, min(start+group, query))]
        union = merge(run for row in lists for run in row)
        global_runs.extend(union)
        size = sum(b-a for a, b in union)
        result.loaded += size
        result.tiles += ceil(size/tile)
        result.max_tiles = max(result.max_tiles, ceil(size/tile))
        result.masks += ceil(len(lists)*size/8)
        result.mask_tests += len(lists)*size
        if config.gather_enabled:
            segments, extra = gather(union, width, config.dsa_transaction_bytes)
            result.segments += segments
            result.extra += extra
        # Map each row's ranges into ranks within the packed union. A tile
        # touching two disjoint ranges of the same row only updates it once.
        offsets, pos = [], 0
        for a, b in union:
            offsets.append((a, b, pos))
            pos += b-a
        for row in lists:
            last = -1
            for a, b in row:
                left, _, base = next(x for x in offsets if x[0] <= a < x[1])
                first = (base+a-left)//tile
                stop = (base+b-left-1)//tile
                result.updates += stop-max(first, last+1)+1
                last = stop
                result.merge_ops += (b-a)*(len(lists)-1).bit_length()
        if len(lists) > 1:
            result.merge_ops += len(lists)*size
    union = merge(global_runs)
    result.unique = sum(b-a for a, b in union)
    if config.gather_enabled:
        result.unique_extra = gather(union, width, config.dsa_transaction_bytes)[1]
    return result
