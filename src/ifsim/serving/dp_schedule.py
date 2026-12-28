"""Event-driven DP scheduling. Only a completed round advances visible state."""
from collections import Counter
from dataclasses import replace

from ifsim.execution_engine.cuda import CopyQueues
from ifsim.distributed.fabric import EPS, KernelRound, Flight, RoundTask, advance
from ifsim.serving.schedule import Incompatible


def replay_dp(jobs, plan, cfg, model, slots, closed, transfer, run_round, evaluate,
              max_pages, target, ttft, timeline, fabric, cuda):
    replicas = range(plan.dp)
    queues = [[] for _ in replicas]
    histories = [[] for _ in replicas]
    steps = [0]*plan.dp
    running = {}
    events, assignments = [], []
    rejected = Counter()
    flights = []
    dma = CopyQueues(cuda)
    dma_wall = 0.
    peak_inflight = 0
    copy_wall = 0.
    next_job = 0
    now = 0

    def workload(queue):
        return sum(j.planned_context-j.context for j in queue)

    def launch(r, queue, probe=False, pinned=None):
        # A probe stops at the yield, before the token/clock commit.
        def price(parts, step):
            if pinned:
                parts = list(parts)
                for rank, (pages, states) in pinned.items():
                    lanes, count, held = parts[rank]
                    if max_pages is not None and count+pages > max_pages:
                        return None
                    parts[rank] = (lanes, count+pages, held+states)
            evaluate.replica = r
            return evaluate(parts, step)

        return run_round(r, [replace(j) for j in queue] if probe else queue,
                         histories[r], steps[r], now, [{} for _ in range(plan.ep)],
                         price, not probe and not pinned)

    def trial(r, queue):
        if not queue:
            return 0, {}, {}
        end, proposal = next(launch(r, queue, True))
        return end-now, {x.id: x for x in proposal.lanes}, proposal.cost

    def select():
        # Never inspect in-progress results or use a future completion label.
        free = [r for r in replicas if r not in running]
        # Reservations count toward destination load, slots and memory even
        # before the first byte arrives. Do not relay an in-flight stream.
        planned = [list(q) for q in queues]
        sending, receiving = set(), set()
        for f in flights:
            e = f.event
            b = e["destination_dp"]
            planned[b].append(replace(f.job, replica=b, source=e["destination"]))
            sending.add(e["source_dp"])
            receiving.add(b)
        loads = [workload(q) for q in planned]
        best = None
        if len(free) < 2:
            return None
        for a in free:
            src = queues[a]
            if len(src) < 2 or a in receiving:
                continue
            for j in src:
                if not j.context or (j.last_dp_move is not None and steps[a]-j.last_dp_move <= cfg.cooldown):
                    continue
                w = j.planned_context-j.context
                for b in free:
                    if b in sending:
                        continue
                    dst = planned[b]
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
                        s0, left, _ = trial(a, src)
                        d0, right, dst_cost = trial(b, dst)
                        s1, new_left, src_cost = trial(a, [x for x in src if x is not j])
                        d1, new_right, _ = trial(b, dst+[moved])
                    except Incompatible:
                        rejected["capacity"] += 1
                        continue
                    before, after = left | right, new_left | new_right
                    if j.request.id not in new_right or any(
                            i not in after or after[i].query < lane.query for i, lane in before.items()):
                        rejected["progress"] += 1
                        continue
                    event.update(source_dp=a, destination_dp=b, source=j.source, destination=k)
                    compute = [fabric.compute(a, src_cost, cfg.contention),
                               fabric.compute(b, dst_cost if queues[b] else None, cfg.contention)]
                    wait, concurrent = dma.forecast(event, flights)
                    estimate, delay, serial = fabric.forecast(event, concurrent, compute, cfg.copy_overlap)
                    event["estimated_queue_ms"] = wait
                    estimate += wait
                    if cfg.copy_overlap < 1:
                        serial += wait
                    event.update(estimated_copy_ms=estimate, estimated_source_stall_ms=delay)
                    # Conservative SLO gate. Actual intervals are measured by replay.
                    if any(now+estimate+(d1 if x is j or x.replica == b else s1) >
                           (x.times[-1]+target if x.times else x.request.arrival_ms+ttft)+1e-9
                           for x in src+dst if (target if x.times else ttft) is not None):
                        rejected["deadline"] += 1
                        continue
                    horizon = 1
                    if before == after and all(x.decode for x in after.values()):
                        horizon = min(x.prediction-len(x.times) for x in src+dst if x.request.id in after)
                    # The migrated stream depends on the full copy. Only other
                    # source work can shorten its own projected critical path.
                    predicted = max(estimate+horizon*d1,
                                    serial+delay+horizon*s1)
                    gain = horizon*max(s0, d0)-predicted
                    if cfg.dp_migration == "cost_aware" and gain <= cfg.min_gain_ms:
                        rejected["cost"] += 1
                        continue
                    drop = min(w, loads[a]-loads[b]-w)
                    score = (gain, drop) if cfg.dp_migration == "cost_aware" else (drop, gain)
                    if best is None or score > best[0]:
                        event.update(request=j.request.id, start_ms=now,
                                     horizon=horizon, estimated_gain_ms=gain, load_drop=drop,
                                     baseline_ms=max(s0, d0), source_ms=s1, destination_ms=d1)
                        best = score, event, j
        return best

    while next_job < len(jobs) or running or flights or any(queues):
        for r, task in list(running.items()):
            if task.remaining <= EPS:
                if task.finish(now) is False:
                    continue
                steps[r] += 1
                del running[r]
        for flight in list(flights):
            if flight.phases:
                continue
            flights.remove(flight)
            event, job = flight.event, flight.job
            b = event["destination_dp"]
            job.replica, job.source = b, event["destination"]
            job.migrations += 1
            job.last_dp_move = steps[b]+int(b in running)
            job.last_move = job.last_dp_move
            queues[b].append(job)

        for r in replicas:
            if r not in running:
                for j in queues[r]:
                    j.prediction = cfg.forecast(j, histories[r], model.context)
        while next_job < len(jobs) and jobs[next_job].request.arrival_ms <= now:
            if closed and sum(map(len, queues))+len(flights) >= plan.requests:
                break
            j = jobs[next_job]
            next_job += 1
            if closed:
                j.request = replace(j.request, arrival_ms=now)
            loads = [workload(q) for q in queues]
            counts = list(map(len, queues))
            for f in flights:
                e, moving = f.event, f.job
                b = e["destination_dp"]
                loads[b] += moving.planned_context-moving.context
                counts[b] += 1
            if cfg.dp_policy == "least_loaded":
                j.replica = min(replicas, key=lambda r: (counts[r] >= slots*plan.ep, loads[r], counts[r], r))
            r = j.replica
            j.prediction = j.initial_prediction = cfg.forecast(j, histories[r], model.context)
            queues[r].append(j)
            assignments.append(dict(request=j.request.id, replica=r, at_ms=now, loads=loads))

        while len(flights) < cfg.max_inflight and cfg.dp_migration != "off":
            choice = select()
            if not choice:
                break
            _, event, job = choice
            queues[job.replica].remove(job)
            if job.waiting_since is None:
                job.waiting_since = now
            dma.enqueue(event)
            flights.append(Flight(fabric, event, job, cfg.copy_overlap))
            events.append(event)
            peak_inflight = max(peak_inflight, len(flights))

        ready = dma.issue(flights, now)
        for r in replicas:
            if r in running or not queues[r]:
                continue
            active = [f for f in flights if r in (f.event["source_dp"], f.event["destination_dp"])]
            if any(f.blocked for f in active):
                continue
            pinned = {}
            for f in active:
                e = f.event
                rank = e["source"] if r == e["source_dp"] else e["destination"]
                pages, states = pinned.get(rank, (0, 0))
                pinned[rank] = (pages+e["pinned_pages"], states+1)
            iterator = launch(r, queues[r], pinned=pinned)
            try:
                _, proposal = next(iterator)
            except Incompatible:
                if pinned:
                    continue
                raise
            cost = proposal.cost
            if pinned:
                cost.update(copy_requests=[f.event["request"] for f in active],
                            pinned_pages=sum(x[0] for x in pinned.values()), pinned_by_rank=pinned)
                if len(active) == 1:
                    cost.update(copy_request=active[0].event["request"], pinned_rank=next(iter(pinned)))
            mode = cfg.contention if cfg.dp_migration != "off" else "none"
            if cuda and cuda.arbitration == "kernel":
                running[r] = KernelRound(iterator, cost, fabric, r, mode, cuda, now)
            else:
                running[r] = RoundTask(iterator, cost, cost["ms"], fabric.compute(r, cost, mode))

        arrival = float("inf")
        if next_job < len(jobs) and jobs[next_job].request.arrival_ms > now:
            arrival = jobs[next_job].request.arrival_ms
        if not running and not flights and arrival == float("inf"):
            if any(queues) or next_job < len(jobs):
                raise Incompatible("DP replay cannot advance")
            break
        end = advance(now, ready, running, arrival, cuda.priority if cuda else "fair")
        for f in flights:
            if f.wait:
                f.event[f.wait] += end-now
        if ready:
            dma_wall += end-now
        if flights:
            copy_wall += end-now
        now = end

    # Wall-clock overlap counts an endpoint round even when its progress slows.
    rows = sorted(timeline, key=lambda row: row["start_ms"])
    for e in events:
        cursor = e["dma_start_ms"]
        hidden = 0
        for row in rows:
            if row["start_ms"] >= e["end_ms"]:
                break
            if row["replica"] not in (e["source_dp"], e["destination_dp"]):
                continue
            start = max(cursor, e["dma_start_ms"], row.get("service_start_ms", row["start_ms"]))
            end = min(row["end_ms"], e["end_ms"])
            if end > start:
                hidden += end-start
                cursor = end
        e["hidden_ms"] = min(hidden, e["ms"])
        e["exposed_ms"] = e["ms"]-e["hidden_ms"]
    return dict(peak_inflight=peak_inflight, copy_wall_ms=copy_wall,
                peak_dma=dma.peak, dma_wall_ms=dma_wall,
                stream_wait_ms=sum(e["stream_wait_ms"] for e in events),
                engine_wait_ms=sum(e["engine_wait_ms"] for e in events),
                link_wait_ms=sum(e["link_wait_ms"] for e in events),
                hbm_wait_ms=sum(e["hbm_wait_ms"] for e in events),
                compute_stall_ms=sum(row.get("contention_ms", 0) for row in rows),
                assignments=assignments, events=events, rejected=dict(rejected),
                count=len(events), bytes=sum(e["bytes"] for e in events),
                copy_ms=sum(e["ms"] for e in events), hidden_ms=sum(e["hidden_ms"] for e in events),
                exposed_ms=sum(e["exposed_ms"] for e in events))
