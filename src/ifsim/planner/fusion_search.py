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


def global_search(stage_candidates, tile_candidates=(), top=8):
    """Jointly enumerate bounded fusion and tile choices."""
    from itertools import product

    rows = []
    for fusion in product(*(tuple(x) for x in stage_candidates)):
        for tile in tuple(tile_candidates) or (None,):
            score = sum(
                float(x.get("ms", x)) if isinstance(x, dict) else float(x)
                for x in fusion
            )
            if isinstance(tile, dict):
                score *= float(tile.get("factor", 1))
            rows.append(dict(fusion=fusion, tile=tile, score=score))
    rows.sort(key=lambda x: x["score"])
    return dict(
        candidates=rows[:top],
        total=len(rows),
        exhaustive=len(rows) <= top,
        source="global_fusion_tile_search",
    )
