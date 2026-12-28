"""Analytical SM preemption and cancellation accounting."""


def split(event, at_ms, duration_ms, mode="suspend"):
    if mode not in ("drain", "suspend"):
        raise ValueError("invalid preemption mode")
    start = float(event.get("start_ms", event.get("ready_ms", 0)))
    end = float(event.get("end_ms", start + float(event.get("ms", 0))))
    cut = max(start, min(end, float(at_ms)))
    pause = max(0.0, float(duration_ms)) if cut < end else 0.0
    if mode == "drain":
        pause = 0.0
    return dict(
        event,
        preempted=bool(pause),
        preempt_at_ms=cut,
        preempt_duration_ms=pause,
        end_ms=end + pause,
        remaining_ms=max(0, end - cut),
        source="theoretical_preemption",
    )


def apply(events, at_ms, duration_ms, mode="suspend"):
    rows = [split(e, at_ms, duration_ms, mode) for e in events or ()]
    return dict(
        events=rows,
        preempted=sum(x["preempted"] for x in rows),
        added_ms=sum(x["preempt_duration_ms"] for x in rows),
        mode=mode,
        source="theoretical_preemption",
    )


def cancel(events, request_id):
    """Cancel future work while preserving already completed service."""
    rows = []
    reclaimed = 0.0
    for event in events or ():
        row = dict(event)
        if row.get("id") == request_id or row.get("request_id") == request_id:
            now = float(row.get("start_ms", 0))
            end = float(row.get("end_ms", now))
            reclaimed += max(0, end - now)
            row.update(cancelled=True, end_ms=now, reclaimed_ms=max(0, end - now))
        rows.append(row)
    return dict(
        events=rows,
        reclaimed_ms=reclaimed,
        request_id=request_id,
        source="theoretical_cancel_reclaim",
    )
