"""Row tiles with compacted KV columns."""

from math import ceil


def padded_pairs(rows, tile):
    q, k = tile
    return sum(q * k * ceil(max(rows[i : i + q]) / k) for i in range(0, len(rows), q))
