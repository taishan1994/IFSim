"""Non-draining pipeline. A request owns at most one outstanding submission."""

from bisect import insort
from dataclasses import replace
from math import ceil, inf

from ..cuda import price_round
from ..schedule import Incompatible


def replay(
    jobs,
    plan,
    evaluate,
    size,
    slots,
    budget,
    chunk,
    model,
    block,
    limit,
    closed,
    rank,
    ep_policy,
    timeline,
    cuda,
    pools,
    serving,
    cp_chunks,
    preemption,
    policy,
):
    def pages(j):
        n = j.planned_context
        return ceil(min(model.window or n, n) / block)

    free = [[0.0] * plan.pp for _ in range(plan.dp)]
    seen = [set() for _ in free]
    history = [[] for _ in free]
    steps = [0] * plan.dp
    active = {}
    busy = set()
    waiting = list(jobs)
    inflight = []
    pending = [{} for _ in free]

    def evict(j, reason):
        d, i = j.replica, j.source
        counts[d][i] -= 1
        reserved[d][i] -= pages(j)
        del active[j.request.id]
        if j.context:
            j.preemptions += 1
            j.context = 0
            j.waiting_since = now
            pending[d][j.request.id] = reason
        waiting.append(j)

    now = 0.0
    while waiting or active:
        while inflight and inflight[0][0] <= now:
            finish, chosen, record = inflight.pop(0)
            for job, lane in chosen:
                busy.remove(lane.id)
                job.context = lane.history + lane.query
                job.high = max(job.high, job.context)
                job.replay += lane.replay
                if lane.emit:
                    job.times.append(finish)
                    if len(job.times) == job.request.output:
                        record["finished"].append(lane.id)
                        insort(history[job.replica], len(job.times))
                        del active[lane.id]
        counts = [[0] * plan.ep for _ in free]
        reserved = [[0] * plan.ep for _ in free]
        for j in active.values():
            d, i = j.replica, j.source
            if j.request.id not in busy:
                j.prediction = serving.forecast(j, history[d], model.context)
            counts[d][i] += 1
            reserved[d][i] += pages(j)
        if limit is not None and preemption == "recompute":
            for d in range(plan.dp):
                for i in range(plan.ep):
                    while reserved[d][i] > limit:
                        candidates = [
                            j
                            for key, j in active.items()
                            if (j.replica, j.source) == (d, i) and key not in busy
                        ]
                        if not candidates:
                            raise Incompatible("in-flight reservation exceeds capacity")
                        evict(max(candidates, key=rank), "capacity")
        waiting.sort(
            key=lambda j: (
                j.request.arrival_ms > now,
                -j.request.priority if policy == "priority" else 0,
                j.request.arrival_ms,
            )
        )
        for j in waiting[:]:
            if j.request.arrival_ms > now:
                break
            d = j.replica
            j.prediction = serving.forecast(j, history[d], model.context)
            ranks = range(plan.ep) if ep_policy == "least_loaded" else [j.source]
            choices = [
                i
                for i in ranks
                if counts[d][i] < slots
                and (limit is None or reserved[d][i] + pages(j) <= limit)
            ]
            if (
                not choices
                and policy == "priority"
                and preemption == "recompute"
                and (limit is None or pages(j) <= limit)
            ):
                victims = [
                    v
                    for key, v in active.items()
                    if key not in busy
                    and v.replica == d
                    and v.source in ranks
                    and v.request.priority < j.request.priority
                ]
                for v in sorted(victims, key=lambda x: x.request.priority):
                    evict(v, "priority")
                    if limit is None or reserved[d][v.source] + pages(j) <= limit:
                        choices = [v.source]
                        break
            if not choices:
                continue
            i = j.source = min(choices, key=lambda a: (counts[d][a], reserved[d][a], a))
            if closed and not j.initial_prediction:
                j.request = replace(j.request, arrival_ms=now)
            counts[d][i] += 1
            reserved[d][i] += pages(j)
            active[j.request.id] = j
            waiting.remove(j)
            if not j.initial_prediction:
                j.initial_prediction = j.prediction
        if not active and not waiting:
            break
        wake = min(
            (j.request.arrival_ms for j in waiting if j.request.arrival_ms > now),
            default=inf,
        )
        if inflight:
            wake = min(wake, inflight[0][0])
        for d, clock in enumerate(free):
            if clock[0] > now:
                wake = min(wake, clock[0])
                continue
            ready = sorted(
                (j for key, j in active.items() if j.replica == d and key not in busy),
                key=rank,
            )
            if not ready:
                continue
            if limit is not None and max(reserved[d]) > limit:
                raise Incompatible("forecast exceeds KV capacity")
            candidates = []
            for cap in cp_chunks or [chunk or budget]:
                groups = [[] for _ in counts[d]]
                remaining = [budget] * plan.ep
                chosen = []
                for j in ready:
                    i = j.source
                    if len(groups[i]) >= size or not remaining[i]:
                        continue
                    lane = j.lane(min(cap, remaining[i]))
                    groups[i].append(lane)
                    remaining[i] -= lane.query
                    chosen.append((j, lane))
                parts = [
                    (g, reserved[d][i], counts[d][i] - len(g))
                    for i, g in enumerate(groups)
                ]
                probe = evaluate(parts, steps[d])
                if not probe:
                    continue
                for name, cost in probe.get("_layouts", {None: probe}).items():
                    if not cost:
                        continue
                    if name:
                        cost["cp_layout"] = name
                    profile = cost.pop("_profile")
                    if cuda:
                        price_round(cuda, cost, parts, seen[d])
                        if pools and not pools[d].price(cost):
                            continue
                        profile[0] += cost["cuda"]["overhead_ms"]
                    cost.pop("_program")
                    t = now
                    events = []
                    for stage, duration in enumerate(profile):
                        start = max(t, clock[stage])
                        events.append(
                            {
                                "stage": stage,
                                "start_ms": start,
                                "end_ms": start + duration,
                                "wait_ms": start - t,
                            }
                        )
                        t = start + duration
                    score = (t - now) / sum(l.query for _, l in chosen)
                    candidates.append(
                        (score, t, cap, chosen, cost, events, sum(profile))
                    )
            if not candidates:
                raise Incompatible("no feasible streaming layout")
            _, t, cap, chosen, cost, events, service = min(
                candidates, key=lambda x: x[:3]
            )
            if cuda:
                seen[d].add(cost.pop("_graph_key"))
                if pools:
                    pools[d].commit(cost.pop("_pool_pending"))
            clock[:] = [e["end_ms"] for e in events]
            steps[d] += 1
            for j, lane in chosen:
                busy.add(lane.id)
                if j.waiting_since is not None:
                    j.wait += now - j.waiting_since
                    j.waiting_since = None
                if j.first_start is None:
                    j.first_start = now
                    j.initial_rank = j.source
                    j.initial_replica = d
                    j.wait = now - j.request.arrival_ms
            cost.update(
                ms=t - now,
                replica=d,
                start_ms=now,
                end_ms=t,
                finished=[],
                preempted=pending[d],
                lanes=[dict(vars(l), ep_rank=j.source) for j, l in chosen],
                reserved=list(reserved[d]),
                predicted_outputs={j.request.id: j.prediction for j in ready},
                history_count=len(history[d]),
                chunk_decision={
                    "action": "streaming",
                    "cap": cap,
                    "trials": [
                        {"cap": c, "layout": v.get("cp_layout"), "ms_per_token": s}
                        for s, _, c, _, v, _, _ in candidates
                    ],
                },
                pipeline={
                    "events": events,
                    "inflight": sum(rec["replica"] == d for _, _, rec in inflight) + 1,
                    "service_ms": service,
                },
            )
            pending[d] = {}
            timeline.append(cost)
            inflight.append((t, chosen, cost))
            inflight.sort(key=lambda x: x[0])
            wake = min(wake, t, clock[0])
        if wake == inf:
            raise Incompatible("streaming request exceeds KV reservation")
        now = wake
