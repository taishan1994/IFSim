"""Event-driven DP scheduling. Only a completed round advances visible state."""
from collections import Counter
from dataclasses import replace

from .schedule import Incompatible


def replay_dp(jobs, plan, cfg, model, slots, closed, transfer, run_round, evaluate,
              max_pages, target, ttft, timeline):
    replicas = range(plan.dp)
    queues = [[] for _ in replicas]
    histories = [[] for _ in replicas]
    steps = [0]*plan.dp
    running = {}
    events, assignments = [], []
    rejected = Counter()
    flight = None
    next_job = 0
    now = 0

    def workload(queue):
        return sum(j.planned_context-j.context for j in queue)

    def launch(r, queue, probe=False, pinned=None):
        # A probe stops at the yield, before the token/clock commit.
        def price(parts, step):
            if pinned:
                parts = list(parts)
                rank, pages = pinned
                lanes, count, held = parts[rank]
                if max_pages is not None and count+pages > max_pages:
                    return None
                parts[rank] = (lanes, count+pages, held+1)
            return evaluate(parts, step)

        return run_round(r, [replace(j) for j in queue] if probe else queue,
                         histories[r], steps[r], now, [{} for _ in range(plan.ep)],
                         price, not probe and not pinned)

    def trial(r, queue):
        if not queue:
            return 0, {}
        end, proposal = next(launch(r, queue, True))
        return end-now, {x.id: x for x in proposal.lanes}

    def select():
        # Never inspect in-progress results or use a future completion label.
        free = [r for r in replicas if r not in running]
        loads = [workload(q) for q in queues]
        best = None
        if len(free) < 2:
            return None
        for a in free:
            src = queues[a]
            if len(src) < 2:
                continue
            for j in src:
                if not j.context or (j.last_dp_move is not None and steps[a]-j.last_dp_move <= cfg.cooldown):
                    continue
                w = j.planned_context-j.context
                for b in free:
                    dst = queues[b]
                    if loads[b]+w >= loads[a]:
                        continue
                    ranks = [[x for x in dst if x.source == k] for k in range(plan.ep)]
                    k = min(range(plan.ep), key=lambda i: (len(ranks[i]) >= slots, workload(ranks[i]), i))
                    if len(ranks[k]) >= slots:
                        continue
                    event = transfer(j, k, ranks[k], b)
                    if not event:
                        rejected["capacity"] += 1
                        continue
                    moved = replace(j, replica=b, source=k)
                    try:
                        s0, left = trial(a, src)
                        d0, right = trial(b, dst)
                        s1, new_left = trial(a, [x for x in src if x is not j])
                        d1, new_right = trial(b, dst+[moved])
                    except Incompatible:
                        rejected["capacity"] += 1
                        continue
                    before, after = left | right, new_left | new_right
                    if j.request.id not in new_right or any(
                            i not in after or after[i].query < lane.query for i, lane in before.items()):
                        rejected["progress"] += 1
                        continue
                    # Conservative SLO gate. Actual intervals are measured by replay.
                    if any(now+event["ms"]+(d1 if x is j or x.replica == b else s1) >
                           (x.times[-1]+target if x.times else x.request.arrival_ms+ttft)+1e-9
                           for x in src+dst if (target if x.times else ttft) is not None):
                        rejected["deadline"] += 1
                        continue
                    horizon = 1
                    if before == after and all(x.decode for x in after.values()):
                        horizon = min(x.prediction-len(x.times) for x in src+dst if x.request.id in after)
                    # The migrated stream depends on the full copy. Only other
                    # source work can shorten its own projected critical path.
                    predicted = max(event["ms"]+horizon*d1,
                                    (1-cfg.copy_overlap)*event["ms"]+horizon*s1)
                    gain = horizon*max(s0, d0)-predicted
                    if cfg.dp_migration == "cost_aware" and gain <= cfg.min_gain_ms:
                        rejected["cost"] += 1
                        continue
                    drop = min(w, loads[a]-loads[b]-w)
                    score = (gain, drop) if cfg.dp_migration == "cost_aware" else (drop, gain)
                    if best is None or score > best[0]:
                        event.update(request=j.request.id, source_dp=a, destination_dp=b,
                                     source=j.source, destination=k, start_ms=now, end_ms=now+event["ms"],
                                     unblock_ms=now+(1-cfg.copy_overlap)*event["ms"],
                                     horizon=horizon, estimated_gain_ms=gain, load_drop=drop,
                                     baseline_ms=max(s0, d0), source_ms=s1, destination_ms=d1)
                        best = score, event, j
        return best

    while next_job < len(jobs) or running or flight or any(queues):
        for r, (end, iterator) in list(running.items()):
            if end <= now:
                next(iterator, None)
                steps[r] += 1
                del running[r]
        if flight and flight[0]["end_ms"] <= now:
            event, job = flight
            b = event["destination_dp"]
            job.replica, job.source = b, event["destination"]
            job.migrations += 1
            job.last_dp_move = steps[b]+int(b in running)
            job.last_move = job.last_dp_move
            queues[b].append(job)
            flight = None

        for r in replicas:
            if r not in running:
                for j in queues[r]:
                    j.prediction = cfg.forecast(j, histories[r], model.context)
        while next_job < len(jobs) and jobs[next_job].request.arrival_ms <= now:
            if closed and sum(map(len, queues))+int(bool(flight)) >= plan.requests:
                break
            j = jobs[next_job]
            next_job += 1
            if closed:
                j.request = replace(j.request, arrival_ms=now)
            loads = [workload(q) for q in queues]
            counts = list(map(len, queues))
            if flight:
                e, moving = flight
                b = e["destination_dp"]
                loads[b] += moving.planned_context-moving.context
                counts[b] += 1
            if cfg.dp_policy == "least_loaded":
                j.replica = min(replicas, key=lambda r: (counts[r] >= slots*plan.ep, loads[r], counts[r], r))
            r = j.replica
            j.prediction = j.initial_prediction = cfg.forecast(j, histories[r], model.context)
            queues[r].append(j)
            assignments.append(dict(request=j.request.id, replica=r, at_ms=now, loads=loads))

        if not flight and cfg.dp_migration != "off":
            choice = select()
            if choice:
                _, event, job = choice
                queues[job.replica].remove(job)
                if job.waiting_since is None:
                    job.waiting_since = now
                flight = event, job
                events.append(event)

        for r in replicas:
            if r in running or not queues[r]:
                continue
            pinned = None
            if flight:
                e = flight[0]
                if r in (e["source_dp"], e["destination_dp"]):
                    if now < e["unblock_ms"]:
                        continue
                    rank = e["source"] if r == e["source_dp"] else e["destination"]
                    pinned = rank, e["pinned_pages"]
            iterator = launch(r, queues[r], pinned=pinned)
            try:
                end, proposal = next(iterator)
            except Incompatible:
                if pinned:
                    continue  # retry after the copy releases its reservation
                raise
            if pinned:
                proposal.cost.update(copy_request=e["request"], pinned_pages=pinned[1], pinned_rank=rank)
            running[r] = end, iterator

        times = [end for end, _ in running.values()]
        if next_job < len(jobs) and jobs[next_job].request.arrival_ms > now:
            times.append(jobs[next_job].request.arrival_ms)
        if flight:
            times.extend(t for t in (flight[0]["unblock_ms"], flight[0]["end_ms"]) if t > now)
        if not times:
            if any(queues) or next_job < len(jobs) or flight:
                raise Incompatible("DP replay cannot advance")
            break
        now = min(times)

    # Union of useful endpoint compute intervals, never sum simultaneous ranks.
    rows = sorted(timeline, key=lambda row: row["start_ms"])
    for e in events:
        cursor = e["start_ms"]
        hidden = 0
        for row in rows:
            if row["start_ms"] >= e["end_ms"]:
                break
            if row["replica"] not in (e["source_dp"], e["destination_dp"]):
                continue
            start = max(cursor, row.get("service_start_ms", row["start_ms"]))
            end = min(row["end_ms"], e["end_ms"])
            if end > start:
                hidden += end-start
                cursor = end
        e["hidden_ms"] = min(hidden, e["ms"]*cfg.copy_overlap)
        e["exposed_ms"] = e["ms"]-e["hidden_ms"]
    return dict(assignments=assignments, events=events, rejected=dict(rejected),
                count=len(events), bytes=sum(e["bytes"] for e in events),
                copy_ms=sum(e["ms"] for e in events), hidden_ms=sum(e["hidden_ms"] for e in events),
                exposed_ms=sum(e["exposed_ms"] for e in events))
