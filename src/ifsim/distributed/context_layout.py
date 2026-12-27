"""Causal critical-rank layouts and double-buffered Ring scheduling."""
from functools import lru_cache
from math import ceil

from ifsim.operators.attention import _floor_sum

ALGORITHMS = ("ring", "contiguous", "zigzag", "ulysses", "handoff", "auto")


def _parts(n, p, zigzag):
    """Give each rank floor/ceil(n/p) rows, pairing opposite ends if requested."""
    left, right = 0, n
    for i in range(p):
        rows = n//p+int(i < n % p)
        tail = rows//2 if zigzag else 0
        yield [(left, left+rows-tail), (right-tail, right)]
        left += rows-tail
        right -= tail


@lru_cache(maxsize=512)
def layout(n, a, p, algorithm, qt=0, kt=0):
    """Positions are zero based. Step i receives from rank (r-i) mod p."""
    total = n*a+n*(n+1)//2
    if algorithm == "ulysses":
        return dict(rank_pairs=[total/p]*p, critical_rank=0, imbalance=1.,
                    rows=n, pairs=total, step_pairs=[], packet_rows=ceil((a+n)/p))
    if algorithm == "ring":
        counts = [len(range((r-a) % p, n, p)) for r in range(p)]
        loads = [q*(a+1+(r-a) % p)+p*q*(q-1)//2 for r, q in enumerate(counts)]
        r = max(range(p), key=loads.__getitem__)
        q = counts[r]
        first = a+1+(n-1) % p
        steps = [q*len(range((r-i) % p, first, p))+q*(q-1)//2 for i in range(p)]
        return dict(rank_pairs=loads, critical_rank=r, imbalance=max(loads)*p/total,
                    rows=q, pairs=loads[r], step_pairs=steps, packet_rows=ceil((a+n)/p))

    parts = list(_parts(n, p, algorithm == "zigzag"))
    loads = [sum((hi-lo)*(2*a+lo+hi+1)//2 for lo, hi in part) for part in parts]
    r = max(range(p), key=loads.__getitem__)
    q = sum(y-x for x, y in parts[r])
    steps = []
    tiles = reads = updates = 0
    for i in range(p):
        j = (r-i) % p
        hist = len(range(j, a, p))
        pairs = 0
        offset = 0
        for lo, hi in parts[r]:
            size = hi-lo
            if not size:
                continue
            before = hist+sum(max(0, min(lo, y)-x) for x, y in parts[j])
            active = int(i == 0)
            pairs += size*before+active*size*(size+1)//2
            if kt:
                if active:
                    updates += _floor_sum(before+size+kt, kt)-_floor_sum(before+kt, kt)
                else:
                    updates += size*ceil(before/kt)
                first = qt-offset % qt
                for end in range(first, size+1, qt):
                    length = before+active*end
                    reads += length
                    tiles += ceil(length/kt)
                if offset+size == q and q % qt:
                    length = before+active*size
                    reads += length
                    tiles += ceil(length/kt)
            else:
                updates += size*int(before > 0 or active)
            offset += size
        steps.append(pairs)
    packet = max(len(range(j, a, p))+sum(y-x for x, y in part) for j, part in enumerate(parts))
    return dict(rank_pairs=loads, critical_rank=r, imbalance=max(loads)*p/total, rows=q,
                pairs=loads[r], step_pairs=steps, packet_rows=packet, tile_counts=(tiles, reads, updates))


def hidden_ms(steps, compute, communication, fraction):
    """Each transfer can overlap only the current block, never the last one."""
    packet = communication/(len(steps)-1)
    unit = compute/sum(steps)
    return min(communication, fraction*sum(min(packet, n*unit) for n in steps[:-1]))
