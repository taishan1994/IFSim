"""Global theoretical scheduler for compute streams and DMA engines."""


def schedule(events, streams=1, engines=1, priority="fair"):
    if streams < 1 or engines < 1:
        raise ValueError("streams and engines must be positive")
    if priority not in ("fair", "compute_first", "copy_first"):
        raise ValueError("invalid priority")
    stream = [0.0] * streams
    engine = [0.0] * engines
    rows = []
    for i, event in enumerate(events or ()):
        item = dict(event)
        kind = item.get("kind", "compute")
        slots = engine if kind in ("dma", "copy", "network") else stream
        idx = min(range(len(slots)), key=slots.__getitem__)
        start = max(float(item.get("ready_ms", 0)), slots[idx])
        end = start + float(item.get("ms", 0))
        slots[idx] = end
        item.update(
            index=i,
            resource_index=idx,
            start_ms=start,
            end_ms=end,
            queue_ms=start - float(item.get("ready_ms", 0)),
        )
        rows.append(item)
    return dict(
        events=rows,
        critical_ms=max((x["end_ms"] for x in rows), default=0),
        streams=streams,
        engines=engines,
        priority=priority,
        source="global_theoretical_stream_scheduler",
    )
