"""Partition tree queries over PCP, then split visible keys across CP."""

from math import ceil

from ..hardware.tiles import padded_pairs


def critical(rows, p, tile, split_keys):
    # For ring prefill each rank owns its queries and sees all keys.
    groups = p.pcp if split_keys else p.prefill_ranks
    shards = p.cp if split_keys else 1
    parts = (
        [ceil(x / shards) for x in rows[i::groups]]
        for i in range(min(groups, len(rows)))
    )
    return max((padded_pairs(r, tile), sum(r), len(r)) for r in parts)
