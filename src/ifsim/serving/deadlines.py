"""Read-only admission trials for an open, non-draining pipeline."""

from math import inf, isfinite


def trials(caps, candidates, adaptive, spec, decode_only):
    """Find the largest locally feasible cap. Keep every priced layout for ranking."""
    for expand in ((True, False) if spec else (True,)):
        if not expand and candidates:
            break
        for cap in caps:
            start = len(candidates)
            yield cap, expand
            if not adaptive:
                continue

            def on_time(first):
                return any(x[4]["forecast"]["itl_excess_ms"] <= 1e-9 for x in candidates[first:])

            if on_time(start) and any(x[4]["forecast"]["ttft_excess_ms"] <= 1e-9
                                       and x[4]["forecast"]["itl_excess_ms"] <= 1e-9
                                       for x in candidates[start:]):
                continue
            low, high = 0, cap
            while low + 1 < high:
                mid = (low + high) // 2
                first = len(candidates)
                yield mid, expand
                if on_time(first):
                    low = mid
                else:
                    high = mid
            if not low and decode_only:
                yield 0, expand


def rank(candidate):
    score, end, cap, _, cost, *_ = candidate
    forecast = cost.get("forecast")
    if forecast is None:
        return score, end, cap
    gap, first = forecast["itl_excess_ms"], forecast["ttft_excess_ms"]
    return gap > 1e-9, gap, first > 1e-9, first, score, end, cap


def forecast(chosen, ready, inflight, d, t, events, target, ttft, tail, rollback):
    """Reserve the next decode through occupied stages, including the trial."""
    missed, late, constraints = 0., 0., []
    ids = set()

    def check(kind, job, finish, deadline):
        nonlocal missed, late
        excess = max(0., finish - deadline)
        if kind == "itl":
            missed = max(missed, excess)
        else:
            late = max(late, excess)
        constraints.append(dict(request=job.request.id, metric=kind, projected_ms=finish,
                                deadline_ms=deadline, excess_ms=excess))

    def next_end(job, start, history, amount, decode):
        profile = tail(job, history, amount, decode)
        if profile is None:
            return inf
        for event, service in zip(events, profile):
            start = max(start, event["end_ms"]) + service
        return start

    for j, lane in chosen:
        ids.add(lane.id)
        if j.times and target is not None:
            check("itl", j, t + rollback, j.times[-1] + target)
        if not j.times and ttft is not None:
            end = t + rollback
            history = lane.history + lane.query
            if not lane.emit:
                end = next_end(j, end, history, j.request.prompt - history, False)
            check("ttft", j, end, j.request.arrival_ms + ttft)
    if target is not None:
        for finish, batch, record in inflight:
            if record["replica"] != d:
                continue
            if not isfinite(finish):
                finish = record["pipeline"]["events"][-1]["end_ms"]
            for j, lane in batch:
                commits = record.get("speculation", {}).get(lane.id, {}).get("committed", 1)
                if lane.emit and len(j.times) + commits < j.request.output:
                    history = lane.history + (commits if lane.emit > 1 else lane.query)
                    check("itl", j, next_end(j, finish, history, 1, True), finish + target)
        for j in ready:
            if j.times and j.request.id not in ids:
                check("itl", j, next_end(j, j.times[-1], j.context, 1, True), j.times[-1] + target)
    if ttft is not None:
        for j in ready:
            if not j.times and j.request.id not in ids:
                start = j.context or j.cached
                check("ttft", j, next_end(j, t, start, j.request.prompt - start, False),
                      j.request.arrival_ms + ttft)
    return dict(itl_excess_ms=missed, ttft_excess_ms=late, constraints=constraints,
                reason="decoder_deadline" if missed > 1e-9 else
                "first_token_deadline" if late > 1e-9 else "feasible")
