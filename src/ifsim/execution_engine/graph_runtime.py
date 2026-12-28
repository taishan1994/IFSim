"""CUDA Graph capture and fallback accounting."""


def evaluate(shapes, captured=(), capture_us=0.0, replay_us=0.0, launch_us=0.0):
    captured = set(tuple(x) if isinstance(x, (list, tuple)) else x for x in captured)
    rows = []
    total = 0.0
    for shape in shapes:
        key = tuple(shape) if isinstance(shape, (list, tuple)) else shape
        hit = key in captured
        ms = (replay_us if hit else launch_us + capture_us) / 1000
        total += ms
        rows.append(
            dict(shape=key, hit=hit, mode="replay" if hit else "eager_fallback", ms=ms)
        )
    return dict(
        events=rows,
        hit_rate=sum(r["hit"] for r in rows) / len(rows) if rows else 0.0,
        total_ms=total,
        source="theoretical_graph_runtime",
    )
