"""Bounded global fusion candidate accounting."""

from itertools import product


def candidates(stages, top=1):
    rows = []
    for path in product(*(tuple(s) for s in stages)):
        if len(rows) >= max(1, top) * max(1, len(stages)):
            break
        rows.append(
            dict(
                path=path,
                score=sum(
                    float(x.get("ms", x)) if isinstance(x, dict) else float(x)
                    for x in path
                ),
            )
        )
    return dict(
        candidates=rows,
        exhaustive=len(rows) == 1 or len(rows) < max(1, top) * max(1, len(stages)),
        bound=min((r["score"] for r in rows), default=0.0),
        source="theoretical_fusion_search",
    )
