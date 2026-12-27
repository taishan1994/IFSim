"""Physical GPU group occupancy for energy accounting under overlapping microbatches."""

from collections import defaultdict
from math import fsum, isclose


def busy(spans):
    last = 0.0
    durations = []
    for start, end in sorted(spans):
        if end < start or start < 0:
            raise ValueError("invalid GPU occupation")
        durations.append(max(0.0, end - max(start, last)))
        last = max(last, end)
    return fsum(durations)


def activity(result, plan, draft_tp=1):
    main = defaultdict(list)
    local = defaultdict(list)
    dedicated = defaultdict(list)
    width = plan.cards // plan.dp // plan.pp

    for row in result.timeline:
        replica = row.get("replica", 0)
        events = row.get("pipeline", {}).get("events", ())
        if events:
            for e in events:
                main[replica, e["stage"]].append((e["start_ms"], e["end_ms"]))
        else:
            # The synchronous API reserves the entire model for its round.
            for stage in range(plan.pp):
                main[replica, stage].append((row["start_ms"], row["end_ms"]))
        draft = row.get("draft", {})
        for e in draft.get("passes", ()):
            local[replica, plan.pp - 1].append((e["start_ms"], e["end_ms"]))
        for worker in draft.get("workers", ()):
            for e in worker["passes"]:
                dedicated[worker["worker"]].append((e["start_ms"], e["end_ms"]))

    target = width * fsum(busy(v) for v in main.values())
    combined = width * fsum(
        busy(main[k] + local[k]) for k in main.keys() | local.keys()
    )
    remote = draft_tp * fsum(busy(v) for v in dedicated.values())
    return dict(
        target=target, colocated_draft=max(0, combined - target), draft_pool=remote
    )


def states(total, work, loading=0):
    used = work + loading
    if used > total and not isclose(used, total, rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError("busy and loading service exceed card inventory")
    return dict(busy=work, loading=loading, idle=max(0, total - used))
