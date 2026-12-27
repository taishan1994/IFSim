"""Stage FIFO with arrivals, in-flight KV reservations and token feedback."""

from collections import deque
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
    window,
    block,
    limit,
    closed,
    rank,
    ep_policy,
    timeline,
    cuda,
    pools,
):
    def pages(j):
        n = j.request.prompt + j.request.output - 1
        return ceil(min(window or n, n) / block)

    for replica in range(plan.dp):
        todo = deque(jobs[replica :: plan.dp])
        free = [0.0] * plan.pp
        inflight = deque()
        active = {}
        busy = set()
        seen = set()
        now = 0.0
        step = 0
        while todo or active:
            while inflight and inflight[0][0] <= now:
                finish, chosen, record = inflight.popleft()
                for job, lane in chosen:
                    busy.remove(lane.id)
                    job.context = job.high = lane.history + lane.query
                    if lane.emit:
                        job.times.append(finish)
                        if len(job.times) == job.request.output:
                            record["finished"].append(lane.id)
                            del active[lane.id]
            counts = [0] * plan.ep
            reserved = [0] * plan.ep
            for j in active.values():
                counts[j.source] += 1
                reserved[j.source] += pages(j)
            blocked = False
            while todo and todo[0].request.arrival_ms <= now:
                j = todo[0]
                available = [
                    i
                    for i in range(plan.ep)
                    if counts[i] < slots
                    and (limit is None or reserved[i] + pages(j) <= limit)
                ]
                if ep_policy == "round_robin":
                    available = [i for i in available if i == j.source]
                if not available:
                    blocked = True
                    break
                j.source = min(available, key=lambda i: (counts[i], reserved[i], i))
                if closed:
                    j.request = replace(j.request, arrival_ms=now)
                counts[j.source] += 1
                reserved[j.source] += pages(j)
                active[j.request.id] = todo.popleft()
                j.initial_prediction = j.prediction = j.request.output
            if not active and not todo:
                break
            wake = min(
                inflight[0][0] if inflight else inf,
                todo[0].request.arrival_ms if todo and not blocked else inf,
            )
            if now < free[0]:
                now = min(free[0], wake)
                continue
            ready = sorted(
                (j for key, j in active.items() if key not in busy), key=rank
            )
            if not ready:
                if wake == inf:
                    raise Incompatible("streaming request exceeds KV reservation")
                now = wake
                continue
            groups = [[] for _ in counts]
            remaining = [budget] * plan.ep
            chosen = []
            for j in ready:
                i = j.source
                if len(groups[i]) >= size or not remaining[i]:
                    continue
                lane = j.lane(min(chunk or budget, remaining[i]))
                groups[i].append(lane)
                remaining[i] -= lane.query
                chosen.append((j, lane))
            parts = [(g, reserved[i], counts[i] - len(g)) for i, g in enumerate(groups)]
            step += 1
            cost = evaluate(parts, step)
            if cost is None:
                raise Incompatible("streaming PP memory capacity")
            profile = cost.pop("_profile")
            if cuda:
                price_round(cuda, cost, parts, seen)
                if pools:
                    if not pools[replica].price(cost):
                        raise Incompatible("streaming graph pool")
                    pools[replica].commit(cost.pop("_pool_pending"))
                seen.add(cost.pop("_graph_key"))
                profile[0] += cost["cuda"]["overhead_ms"]
            cost.pop("_program")
            t = now
            events = []
            for stage, duration in enumerate(profile):
                start = max(t, free[stage])
                events.append(
                    {
                        "stage": stage,
                        "start_ms": start,
                        "end_ms": start + duration,
                        "wait_ms": start - t,
                    }
                )
                free[stage] = t = start + duration
            for j, lane in chosen:
                busy.add(lane.id)
                if j.first_start is None:
                    j.first_start = now
                    j.initial_rank = j.source
                    j.initial_replica = replica
                    j.wait = now - j.request.arrival_ms
            cost.update(
                ms=t - now,
                replica=replica,
                start_ms=now,
                end_ms=t,
                finished=[],
                lanes=[dict(vars(l), ep_rank=j.source) for j, l in chosen],
                reserved=reserved,
                chunk_decision={"action": "streaming"},
                pipeline={
                    "events": events,
                    "inflight": len(inflight) + 1,
                    "service_ms": sum(profile),
                },
            )
            timeline.append(cost)
            inflight.append((t, chosen, cost))
            now = min(free[0], wake)
