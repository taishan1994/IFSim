"""Shared critical-path accounting for static and streaming results."""

from collections import defaultdict


def _interval(row):
    start = row.get("start_ms", row.get("ready_ms", 0.0))
    end = row.get("end_ms", row.get("finish_ms", row.get("completion_ms", start)))
    try:
        return float(start), float(end)
    except (TypeError, ValueError):
        return 0.0, 0.0


def trace(result):
    """Build one normalized clock from committed timeline and kernel events."""
    rows = []
    execution = getattr(result, "execution", None) or {}
    for item in execution.get("integrated_trace", ()) or ():
        if isinstance(item, dict):
            start, end = _interval(item)
            rows.append(
                dict(
                    kind=item.get("phase", item.get("kind", "kernel")),
                    start_ms=start,
                    end_ms=end,
                    stage=item.get("stage"),
                    source="execution",
                )
            )
    for item in getattr(result, "timeline", ()) or ():
        if not isinstance(item, dict):
            continue
        start, end = _interval(item)
        if end > start or item.get("integrated_trace"):
            rows.append(
                dict(
                    kind=item.get("kind", item.get("phase", "batch")),
                    start_ms=start,
                    end_ms=end,
                    stage=item.get("stage"),
                    source="timeline",
                )
            )
    requests = getattr(result, "requests", ()) or ()
    for item in requests:
        start, end = _interval(item)
        if end > start:
            rows.append(
                dict(
                    kind="request",
                    id=item.get("id"),
                    start_ms=start,
                    end_ms=end,
                    source="request",
                )
            )
    if not rows:
        return {"clock": "phase", "critical_ms": 0.0, "events": 0, "spans": []}
    edges = sorted(rows, key=lambda x: (x["start_ms"], x["end_ms"]))
    finish = 0.0
    for row in edges:
        finish = max(finish, row["end_ms"])
    return {
        "clock": "unified",
        "critical_ms": finish - min(r["start_ms"] for r in edges),
        "events": len(edges),
        "spans": edges,
    }


def attach(result, report):
    clock = trace(result)
    report["clock_trace"] = clock
    return clock
