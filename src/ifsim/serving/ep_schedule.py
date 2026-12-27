"""Synchronous expert groups. Ownership changes only at round boundaries."""
from math import ceil

from ifsim.serving.schedule import Incompatible


def assign(ready, ep, slots, policy):
    """Rebalance only jobs that have never started. No KV migration."""
    if policy == "least_loaded":
        sizes, load = [0]*ep, [0]*ep
        for job in ready:
            if job.first_start is not None:
                sizes[job.source] += 1
                load[job.source] += job.planned_context-job.context
        for job in ready:
            if job.first_start is None:
                i = min(range(ep), key=lambda r: (sizes[r] >= slots, load[r], sizes[r], r))
                job.source = i
                sizes[i] += 1
                load[i] += job.planned_context
    # Preserve priority and deadline order, including new high-priority jobs.
    queues = [[] for _ in range(ep)]
    for job in ready:
        queues[job.source].append(job)
    return queues


def joint_round(queues, slots, budget, chunk, block, window, max_pages, preemption,
                evaluate, now, target, ttft, caches, step):
    from ifsim.serving.continuous import Candidate, choose_round

    groups = len(queues)
    chosen, paused, decisions = [], set(), []
    proposed = {}
    for i, queue in enumerate(queues):
        if not queue:
            decisions.append({})
            continue

        def isolated(lanes, pages, held, i=i):
            parts = [([], 0, 0)]*groups
            parts[i] = (lanes, pages, held)
            return evaluate(parts, step)

        candidate, held, info = choose_round(queue, slots, budget, chunk, block, window,
                                             max_pages, preemption, isolated, now, target, ttft, caches[i])
        paused.update(held)
        decisions.append(info)
        for job, lane in zip(queue, candidate.lanes):
            chosen.append(job)
            proposed[job.request.id] = lane

    def pages(n):
        return ceil(min(n, window or n)/block)

    probes = 0
    def probe(lanes, held):
        nonlocal probes
        probes += 1
        parts, used = [], []
        for queue in queues:
            active = [lanes[j.request.id] for j in queue if j.request.id in lanes]
            kept = [j for j in queue if j.request.id in held]
            actual = sum(pages(x.history+x.query) for x in active)+sum(pages(j.context) for j in kept)
            required = actual
            if preemption == "none":
                required = sum(pages(j.planned_context) for j in queue
                               if j.request.id in lanes or j.request.id in held)
            if max_pages is not None and required > max_pages:
                return None
            used.append(actual)
            parts.append((active, required, len(kept)))
        cost = evaluate(parts, step)
        if not cost:
            return None
        reserved = [part[1] for part in parts]
        cost["ep"].update(pages=used, reserved_pages=reserved)
        return Candidate([x for part in parts for x in part[0]], sum(used), sum(reserved), cost)

    # A joint launch can need more receive space than any isolated probe.
    # First reduce prompt work; remove the lowest-priority lane only as a last resort.
    selected = probe(proposed, paused)
    while not selected:
        if any(l.query > 1 for l in proposed.values()):
            proposed = {j.request.id: j.lane(max(1, proposed[j.request.id].query//2)) for j in chosen}
        elif len(chosen) > 1:
            victim = max(chosen, key=lambda j: (not proposed[j.request.id].decode,
                                                  queues[j.source].index(j), j.source))
            chosen.remove(victim)
            del proposed[victim.request.id]
            if victim.context and preemption == "none":
                paused.add(victim.request.id)
        else:
            raise Incompatible("EP receive buffers exceed memory")
        selected = probe(proposed, paused)

    baseline = selected
    decoders = [j for j in chosen if proposed[j.request.id].decode]
    remaining = min((j.times[-1]+target-now for j in decoders), default=None) if target else None
    action = "within_budget" if decoders else "prefill"
    # Use the shared completion time for every source. Protect existing
    # decoders first, then the earliest first-token deadline and its forecast.
    prompts = [j for j in chosen if not j.times]
    lead = min(prompts, key=lambda j: j.request.arrival_ms) if prompts and ttft else None
    limit = remaining
    if lead:
        info = decisions[lead.source].get("ttft_decision", {})
        slack = lead.request.arrival_ms+ttft-now-info.get("tail_ms", 0)
        limit = slack if limit is None else min(limit, slack)

    if limit is not None and selected.cost["ms"] > limit+1e-9:
        # Bound every discretionary row count by a common cap. Probe the
        # complete EP group each time, then refine the largest feasible cap.
        def trim(cap, keep_lead):
            held = set(paused)
            lanes = {}
            for j in chosen:
                lane = proposed[j.request.id]
                if lane.decode or (keep_lead and j is lead):
                    lanes[lane.id] = lane
                elif cap:
                    lanes[lane.id] = j.lane(min(cap, lane.query))
                elif j.context:
                    held.add(lane.id)
            return (probe(lanes, held) if lanes else None), held

        def fit(deadline, keep_lead):
            best, held = trim(0, keep_lead)
            if not best or best.cost["ms"] > deadline+1e-9:
                return None
            lo, hi = 0, max(l.query for l in proposed.values())+1
            while hi-lo > 1:
                mid = (lo+hi)//2
                trial, kept = trim(mid, keep_lead)
                if trial and trial.cost["ms"] <= deadline+1e-9:
                    lo, best, held = mid, trial, kept
                else:
                    hi = mid
            return best, held

        choice = fit(limit, bool(lead))
        if choice:
            selected, paused = choice
            action = "ttft_adjust" if lead else "shrink"
        elif remaining is not None and baseline.cost["ms"] > remaining+1e-9:
            choice = fit(remaining, False)
            if choice:
                selected, paused = choice
                action = "shrink"
            else:
                alone, kept = trim(0, False)
                if alone:
                    selected, paused = alone, kept
                action = "decode_overrun"
        if decoders and len(selected.lanes) == len(decoders) and action != "decode_overrun":
            action = "decode_only"

    details = dict(source_decisions=decisions)
    if target is not None or ttft is not None:
        details["chunk_decision"] = dict(action=action, remaining_ms=remaining, probes=probes,
            unconstrained_ms=baseline.cost["ms"], unconstrained_tokens=baseline.cost["tokens"],
            prefill_tokens=sum(x.query for x in selected.lanes if not x.decode),
            decode_tokens=len(decoders), paused=sorted(paused))
    if ttft is not None:
        details["ttft_decision"] = dict(request=lead.request.id if lead else None,
            status=("no_prompt" if not lead else "blocked" if not any(x.id == lead.request.id for x in selected.lanes)
                    else "on_track" if selected.cost["ms"] <= slack+1e-9 else "at_risk"))
    return selected, paused, details
