"""Non-draining pipeline. A request owns at most one outstanding submission."""

from bisect import insort
from dataclasses import replace
from math import ceil, inf

from ifsim.execution_engine.cuda import price_round
from ifsim.serving.schedule import Incompatible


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
    transfer,
    import_cost,
    background,
    fabric,
    spec=None,
    target=None,
    ttft=None,
):
    from .fleet import running
    fleet=running.get()
    dynamic = spec is not None or serving.kv_lookahead is not None
    held = {}
    if spec and spec.resources:
        def verify_price(job, lane):
            evaluate.replica = job.replica
            parts = [([lane], count(lane.history+lane.query), 0) if i == job.source
                     else ([],0,0) for i in range(plan.ep)]
            bill = evaluate(parts, steps[job.replica])
            options = (bill or {}).get("_layouts", {None:bill})
            return min((v["ms"] for v in options.values() if v), default=None)
        spec.verify_price = verify_price

    def count(n):
        return ceil(n / block) if model.o_groups else ceil(min(model.window or n, n) / block)

    def pages(j):
        if not dynamic:
            return count(j.planned_context)
        if j.request.id in held:
            return held[j.request.id]
        return count(max(j.context or j.cached, j.high) + 1)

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
        loaded.discard(j.request.id)
        del active[j.request.id]
        if spec:
            spec.depth.pop(j.request.id, None)
            if spec.independent and spec.independent.cards:
                spec.independent.release(j.request.id)
        if fleet and fleet.prefix and j.request.id in fleet.prefix.pending:
            fleet.prefix.unpin(j.request.id)
            j.cached = 0
            fleet.prefix.read[j.request.id] = 0
            fleet.prefix.hits[j.request.id] = 0
        if j.context:
            j.preemptions += 1
            j.context = 0
            if fleet and fleet.prefix:
                j.cached=0
            j.waiting_since = now
            pending[d][j.request.id] = reason
        waiting.append(j)

    copies = []
    from ..distributed.dma import Engines

    copying = []
    from ..execution_engine.fair import Fair, Joint

    joint = serving.dma_policy in ("joint", "kernel")
    fair = joint or serving.dma_policy == "fair"
    dma = (Joint if joint else Fair if fair else Engines)(cuda, serving, fabric)
    from ifsim.planner.integration import current
    if joint and current() and current().timeline:
        from ifsim.planner.pricing import applied
        applied("timeline")
        dma.timeline = current().timeline
        dma.windows = tuple(dict(start=w.start_ms, end=w.end_ms, load={w.resource: w.fraction})
                            for w in dma.timeline.reservations)
    arena = getattr(evaluate, "arena", None)
    from ifsim.execution_engine.calendar import Retirement
    fences=Retirement(arena) if arena and arena.retire_us else None
    from ifsim.planner.pricing import active as price_context
    state = price_context.get() or {}
    host = current().host if current() else None
    outgoing = None
    if host and host.flow_control:
        from .packets import Buffer
        state["packets"] = outgoing = Buffer(host)
    blocked = [None] * plan.dp
    loaded = set()
    importing = []
    prices = {}
    now = 0.0
    while waiting or active:
        dma.reserved = [x for x in dma.reserved if x["end"] > now]
        if joint:
            inflight = sorted(
                [(rec["end_ms"], chosen, rec) for _, chosen, rec in inflight],
                key=lambda x: x[0],
            )
        while inflight and inflight[0][0] <= now:
            finish, chosen, record = inflight.pop(0)
            if fences:
                fences.complete(record["replica"],record["integrated_memory"],finish)
            for job, lane in chosen:
                busy.remove(lane.id)
                held.pop(lane.id, None)
                outcome = record.get("speculation", {}).get(lane.id)
                job.context = lane.history + (
                    outcome["committed"] if outcome else lane.query
                )
                job.high = max(job.high, job.context)
                job.replay += lane.replay
                if fleet and fleet.prefix:
                    fleet.prefix.finish(job,lane)
                if lane.emit:
                    job.times.extend(
                        [finish] * (outcome["committed"] if outcome else 1)
                    )
                    if finish>getattr(job.request,"deadline",inf) and len(job.times)<job.request.output:
                        job.request=replace(job.request,output=len(job.times))
                    if outgoing:
                        start = state.get("client_arrivals",{}).get(lane.id, job.request.arrival_ms)
                        outgoing.submit(job,finish,outcome["committed"] if outcome else 1,start)
                    if len(job.times) == job.request.output:
                        record["finished"].append(lane.id)
                        insort(history[job.replica], len(job.times))
                        del active[lane.id]
            if spec:
                spec.draft(
                    chosen,
                    record,
                    [0] * plan.pp if joint else free[record["replica"]],
                    dma,
                    budget,
                )
                busy.update(spec.ready)
        if spec:
            for key, end in list(spec.ready.items()):
                if end <= now:
                    busy.remove(key)
                    del spec.ready[key]
        if fair:
            copying.sort(key=lambda pair: pair[1]["end_ms"])
            for e in importing[:]:
                if e["end_ms"] <= now:
                    busy.difference_update(e["ids"])
                    loaded.update(e["ids"])
                    importing.remove(e)
        while copying and copying[0][1]["end_ms"] <= now:
            j, event = copying.pop(0)
            j.source = event["dst_rank"]
            j.replica = event["dst_replica"]
            j.migrations += 1
            j.last_move = sum(steps)
            busy.remove(j.request.id)
        next_fleet=inf
        if fleet:
            next_fleet=fleet.tick(now,waiting,active,copying)
            for d in fleet.reset:
                seen[d].clear()
                history[d].clear()
                steps[d]=0
                if pools:
                    from ifsim.execution_engine.graph_pool import GraphPool
                    old=pools[d]
                    pools[d]=GraphPool(old.cfg,old.stages,plan.ep,old.capacity,old.arena)
            fleet.reset.clear()
        if not active and not waiting:
            break
        bg = [background.state(d, now) if background else None for d in range(plan.dp)]
        counts = [[0] * plan.ep for _ in free]
        reserved = [[s["pages"] if s else 0] * plan.ep for s in bg]
        for j in active.values():
            d, i = j.replica, j.source
            if j.request.id not in busy:
                j.prediction = serving.forecast(j, history[d], model.context)
            counts[d][i] += 1
            reserved[d][i] += pages(j)
        for j, e in copying:
            reserved[e["dst_replica"]][e["dst_rank"]] += pages(j)
            counts[e["dst_replica"]][e["dst_rank"]] += 1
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
        if fleet:
            waiting.sort(key=fleet.order)
        for j in waiting[:]:
            if j.request.arrival_ms > now:
                break
            if fleet:
                def reservation(d,cached,j=j):
                    candidate=replace(j,replica=d,cached=cached,prediction=serving.forecast(j,history[d],model.context))
                    return pages(candidate)
                if not fleet.select(j,active,counts,reserved,slots,free,ep_policy,limit,reservation):
                    continue
            elif serving.dp_policy == "least_loaded" and not j.initial_prediction:
                j.replica = min(
                    range(plan.dp),
                    key=lambda x: (min(counts[x]), sum(reserved[x]), free[x][0]),
                )
            d = j.replica
            j.prediction = serving.forecast(j, history[d], model.context)
            ranks = range(plan.ep) if not fleet and ep_policy == "least_loaded" else [j.source]
            choices = [
                i
                for i in ranks
                if counts[d][i] < slots
                and (limit is None or reserved[d][i] + pages(j) <= limit)
            ]
            if (
                not choices
                and not fleet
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
            if fleet:
                fleet.accept(j)
            if not j.initial_prediction:
                j.initial_prediction = j.prediction
        wake = min(
            (j.request.arrival_ms for j in waiting if j.request.arrival_ms > now),
            default=inf,
        )
        if fleet and not active and waiting and all(j.initial_prediction for j in waiting):
            raise Incompatible("no legal reservation after preemption")
        wake=min(wake,next_fleet)
        if spec and spec.ready:
            wake = min(wake, min(spec.ready.values()))
        if inflight:
            wake = min(wake, inflight[0][0])
        while len(copying) < serving.max_inflight and (
            serving.dp_migration != "off" or serving.migration != "off"
        ):
            if serving.max_inflight == 1 and min(dma.engines) > now:
                break
            move = choose_copy(
                active,
                busy,
                counts,
                reserved,
                slots,
                limit,
                pages,
                steps,
                prices,
                serving,
                transfer,
                now,
                copying,
                fleet.warmed if fleet else None,
            )
            if not move:
                break
            j, e = move
            d, i = e["dst_replica"], e["dst_rank"]
            e = dma.preview(now, e, d)
            dma.commit(e)
            copying.append((j, e))
            copying.sort(key=lambda pair: pair[1]["end_ms"])
            copies.append(e)
            busy.add(j.request.id)
            reserved[d][i] += pages(j)
            counts[d][i] += 1
            for unit in {j.replica, d}:
                free[unit][0] = max(
                    free[unit][0],
                    now
                    + (e["ms"] if fair else e["end_ms"] - now)
                    * (1 - serving.copy_overlap),
                )
        if copying:
            wake = min(wake, copying[0][1]["end_ms"])
        from ifsim.planner.pricing import active as pricing_context
        pattern=(pricing_context.get() or {}).get("batches")
        for d, clock in enumerate(free):
            if pattern:
                size=pattern[steps[d]%len(pattern)]
            if joint and dma.occupied(d):
                continue
            if clock[0] > now:
                wake = min(wake, clock[0])
                continue
            ready = sorted(
                (j for key, j in active.items() if j.replica == d and key not in busy),
                key=rank,
            )
            if outgoing:
                blocked_on_output = [outgoing.ready(j.request.id) for j in ready if outgoing.ready(j.request.id)>now]
                if blocked_on_output:
                    wake = min(wake, min(blocked_on_output))
                    ready = [j for j in ready if outgoing.ready(j.request.id)<=now]
            if fair and import_cost:
                groups = [[] for _ in range(plan.ep)]
                for j in ready:
                    if (
                        not j.context
                        and j.request.id not in loaded
                        and len(groups[j.source]) < size
                    ):
                        groups[j.source].append(j.lane(1))
                if any(groups):
                    event = import_cost([(g, 0, 0) for g in groups], d)
                    e = dma.preview(now, event, d)
                    e["ids"] = [l.id for g in groups for l in g]
                    dma.commit(e)
                    dma.imports.append(e)
                    importing.append(e)
                    busy.update(e["ids"])
                    ready = [j for j in ready if j.request.id not in busy]
            if not ready:
                continue
            if limit is not None and max(reserved[d]) > limit:
                raise Incompatible("forecast exceeds KV capacity")
            candidates = []
            retry = inf
            evaluate.replica = d
            from . import deadlines
            from .continuous import Lane
            from functools import lru_cache

            @lru_cache(maxsize=None)
            def future(source, history, amount, decode):
                # Only service is probed. Do not allocate, sample proposals or commit a pool.
                elapsed = [0.] * plan.pp
                while amount:
                    n = min(amount, chunk or budget, budget)
                    query = Lane("preview", history, n, decode, amount == n, 0)
                    trial = [([query] if i == source else [], reserved[d][i],
                              max(0, counts[d][i] - (i == source))) for i in range(plan.ep)]
                    estimate = evaluate(trial, steps[d] + 1)
                    if not estimate:
                        return None
                    profiles = [v["_profile"] for v in estimate.get("_layouts", {None: estimate}).values() if v]
                    if not profiles:
                        return None
                    elapsed = [a + b for a, b in zip(elapsed, min(profiles, key=sum))]
                    amount -= n
                    history += n
                return elapsed

            def tail(job, history, amount, decode):
                return future(job.source, history, amount, decode)

            protected = target is not None or ttft is not None
            caps = cp_chunks or [chunk or budget]
            decoders = any(j.lane(1).decode for j in ready)
            adaptive = protected and any(not j.lane(1).decode for j in ready)
            for cap, expand in deadlines.trials(caps, candidates, adaptive, spec, decoders):
                required = list(reserved[d])
                pin = {}
                groups = [[] for _ in counts[d]]
                remaining = [budget - (bg[d]["rows"] if bg[d] else 0)] * plan.ep
                chosen = []
                for j in ready:
                    i = j.source
                    if not cap and not j.lane(1).decode:
                        continue
                    if len(groups[i]) >= size or not remaining[i]:
                        continue
                    width = (
                        remaining[i]
                        if spec and j.lane(1).decode
                        else min(cap or 1, remaining[i])
                    )
                    if (
                        dynamic
                        and limit is not None
                        and (
                            model.o_groups or not model.window
                            or model.window > (limit - required[i] + pages(j)) * block
                        )
                    ):
                        width = min(
                            width,
                            (limit - required[i] + pages(j)) * block
                            - (j.context or j.cached),
                        )
                    if fleet and fleet.prefix:
                        width = fleet.prefix.bound(j, width)
                    lane = j.lane(width)
                    if spec and expand:
                        lane = spec.expand(lane, width)
                    if dynamic:
                        pin[lane.id] = count(lane.history + lane.query)
                        required[i] += pin[lane.id] - pages(j)
                    groups[i].append(lane)
                    remaining[i] -= lane.query
                    chosen.append((j, lane))
                hard = list(required)
                hard_pin = pin.copy()
                if dynamic:
                    for j, lane in chosen:
                        i = j.source
                        wanted = count(
                            min(
                                j.planned_context,
                                lane.history + lane.query + (serving.kv_lookahead or 0),
                            )
                        )
                        delta = max(0, wanted - pin[lane.id])
                        if limit is not None:
                            delta = min(delta, limit - required[i])
                        required[i] += delta
                        pin[lane.id] += delta
                parts = [
                    (g, required[i], counts[d][i] - len(g))
                    for i, g in enumerate(groups)
                ]
                imported = import_cost(parts, d) if import_cost and not fair else None
                if bg[d]:
                    parts = background.merge(
                        [(g, n - bg[d]["pages"], held) for g, n, held in parts], bg[d]
                    )
                probe = evaluate(parts, steps[d])
                if required != hard and (
                    not probe or not any(probe.get("_layouts", {None: probe}).values())
                ):
                    required, pin = hard, hard_pin
                    parts = [
                        (g, required[i], paused)
                        for i, (g, _, paused) in enumerate(parts)
                    ]
                    probe = evaluate(parts, steps[d])
                if not probe:
                    continue
                for name, cost in probe.get("_layouts", {None: probe}).items():
                    if not cost:
                        continue
                    if name:
                        cost["cp_layout"] = name
                    cost["allocation"] = {
                        "minimum": hard,
                        "reserved": required,
                        "pins": pin,
                    }
                    profile = cost.pop("_profile")
                    if imported:
                        cost["reshard"] = dma.preview(now, imported, d)
                        cost["ops_ms"]["kv_reshard"] = imported["ms"]

                    if cuda:
                        price_round(cuda, cost, parts, seen[d])
                        if pools and not pools[d].price(cost):
                            continue
                        profile[0] += cost["cuda"]["overhead_ms"]
                    cost.pop("_program")
                    t = cost["reshard"]["end_ms"] if imported else now
                    traffic = cost.pop("_stage_traffic", [])
                    events = []
                    for stage, duration in enumerate(profile):
                        start = max(t, clock[stage])
                        end, spans = dma.stage(d, stage, start, duration, traffic)
                        events.append(
                            {
                                "stage": stage,
                                "start_ms": start,
                                "end_ms": end,
                                "segments": spans,
                                "resource_wait_ms": max(0, end - start - duration),
                                "wait_ms": start - t,
                            }
                        )
                        t = end
                    projected, future_events = inflight, events
                    if getattr(dma, "timeline", None):
                        from ifsim.execution_engine.clock import forecast
                        from ifsim.execution_engine.kernel import price
                        for stage, event in enumerate(events):
                            submit = cost["cuda"]["overhead_ms"] if cuda and not stage else 0.
                            event["_slices"] = price(cost["_rank_programs"], stage, dma, d, submit, cost.get("cuda"))
                        if inflight or dma.windows or dma.running or dma.queue or dma.compute or any(dma.queues.values()):
                            future_events, projected = forecast(dma, d, now, events, inflight)
                            t = future_events[-1]["end_ms"]
                    available=fences.at(d,now) if fences else arena
                    if available and available.leases:
                        from ifsim.execution_engine.calendar import leases
                        release = leases(cost, available, now, t, arena.capacity_bytes)
                        if release != inf:
                            retry = min(retry, release)
                            continue
                    if protected:
                        rollback = spec.rollback * sum(l.query - 1 for _, l in chosen if l.emit > 1) if spec else 0
                        cost["forecast"] = deadlines.forecast(
                            chosen, ready, projected, d, t, future_events, target, ttft, tail, rollback)
                    score = (t - now) / sum(l.query for _, l in chosen)
                    candidates.append(
                        (score, t, cap, chosen, cost, events, sum(profile))
                    )
            if not candidates:
                if retry != inf:
                    if blocked[d] is None:
                        blocked[d] = now
                    wake = min(wake, retry)
                    continue
                raise Incompatible("no feasible streaming layout")
            _, t, cap, chosen, cost, events, service = min(
                candidates, key=deadlines.rank
            )
            if arena:
                cost["memory_wait_ms"] = now - blocked[d] if blocked[d] is not None else 0.
                blocked[d] = None
            if "_cache_pending" in cost:
                from ifsim.hardware.cache_state import commit
                commit(cost)
            if cuda:
                seen[d].add(cost.pop("_graph_key"))
                if pools:
                    pools[d].commit(cost.pop("_pool_pending"))
            if "_rank_programs" in cost:
                from ..execution_engine.kernel import price

                programs = cost.pop("_rank_programs")
                for stage, event in enumerate(events):
                    overhead = cost["cuda"]["overhead_ms"] if cuda and not stage else 0
                    if "_slices" not in event:
                        event["_slices"] = price(programs, stage, dma, d, overhead)
            if "reshard" in cost:
                dma.commit(cost["reshard"])
            for event in events:
                dma.reserved.extend(event["segments"])
            if spec:
                rollback = spec.verify(chosen, cost)
                cost["rollback_ms"] = rollback
                t += rollback
                service += rollback
                events[-1]["end_ms"] = events[-1]["end_ms"] + rollback if joint else t
            if bg[d]:
                background.commit(d, t, bg[d])
                cost["background"] = bg[d]
            held.update(cost["allocation"]["pins"])
            if not joint:
                clock[:] = [e["end_ms"] for e in events]
            steps[d] += 1
            for j, _ in chosen:
                prices[d, j.source] = service / sum(l.query for _, l in chosen)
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
                reserved=cost["allocation"]["reserved"],
                predicted_outputs={j.request.id: j.prediction for j in ready},
                history_count=len(history[d]),
                chunk_decision={
                    "action": "streaming",
                    "cap": cap,
                    **({"forecast": cost["forecast"]} if protected else {}),
                    "trials": [
                        {"cap": c, "layout": v.get("cp_layout"), "ms_per_token": s,
                         **({k: v["forecast"][k] for k in ("itl_excess_ms", "ttft_excess_ms")}
                            if protected else {})}
                        for s, _, c, _, v, _, _ in candidates
                    ],
                },
                pipeline={
                    "events": events,
                    "inflight": sum(rec["replica"] == d for _, _, rec in inflight) + 1,
                    "service_ms": service,
                },
            )
            if pattern:
                cost["microbatch_cap"]=size
            pending[d] = {}
            if joint:
                dma.pipeline(cost, now, background)
                if bg[d] and bg[d]["rows"]:
                    background.ready[d] = inf
                t = inf
            timeline.append(cost)
            inflight.append((t, chosen, cost))
            inflight.sort(key=lambda x: x[0])
            if not joint:
                wake = min(wake, t, clock[0])
        if fair:
            wake = dma.advance(now, wake)
        if wake == inf:
            raise Incompatible("streaming request exceeds KV reservation")
        now = wake
    return copies, dma.imports if fair else []


def choose_copy(
    active,
    busy,
    counts,
    reserved,
    slots,
    limit,
    pages,
    steps,
    prices,
    serving,
    transfer,
    now,
    copying,
    allowed=None,
):
    loads = {(d, i): 0 for d, row in enumerate(counts) for i in range(len(row))}
    for j in active.values():
        loads[j.replica, j.source] += max(1, j.planned_context - j.context)
    for j, e in copying:
        rem = max(1, j.planned_context - j.context)
        loads[j.replica, j.source] -= rem
        loads[e["dst_replica"], e["dst_rank"]] += rem
    best = None
    for key, j in active.items():
        if (
            key in busy
            or not j.context
            or (
                j.last_move is not None and sum(steps) - j.last_move <= serving.cooldown
            )
        ):
            continue
        src = (j.replica, j.source)
        rem = max(1, j.planned_context - j.context)
        for (d, i), load in loads.items():
            mode = serving.migration if d == j.replica else serving.dp_migration
            benefit = min(rem, loads[src] - load - rem)
            if (
                mode == "off"
                or (allowed is not None and d not in allowed)
                or benefit <= 0
                or counts[d][i] >= slots
                or (limit is not None and reserved[d][i] + pages(j) > limit)
            ):
                continue
            peers = [v for v in active.values() if (v.replica, v.source) == (d, i)]
            e = transfer(j, i, peers, d)
            if e is None:
                continue
            gain = benefit * prices.get(src, 0) - e["ms"]
            if mode == "cost_aware" and gain <= serving.min_gain_ms:
                continue
            score = benefit if mode == "balance" else gain
            if best is None or score > best[0]:
                e.update(
                    id=key,
                    src_replica=j.replica,
                    src_rank=j.source,
                    dst_replica=d,
                    dst_rank=i,
                    start_ms=now,
                    end_ms=now + e["ms"],
                    estimated_gain_ms=gain,
                )
                best = score, j, e
    if best:
        return best[1:]
