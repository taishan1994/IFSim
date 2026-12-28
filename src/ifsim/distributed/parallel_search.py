"""Unified theoretical parallel-layout candidates."""

from itertools import product


def layouts(cards, values=(1, 2, 4)):
    rows = []
    for tp, pp, dp, ep, cp in product(values, repeat=5):
        if tp * pp * dp * ep * cp <= cards:
            rows.append(
                dict(tp=tp, pp=pp, dp=dp, ep=ep, cp=cp, cards=tp * pp * dp * ep * cp)
            )
    return rows


def select(cards, limit=32):
    rows = layouts(cards)
    return dict(
        candidates=rows[:limit],
        total=len(rows),
        truncated=len(rows) > limit,
        source="theoretical_parallel_search",
    )
