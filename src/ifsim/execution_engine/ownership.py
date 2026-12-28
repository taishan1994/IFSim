"""One local launch graph plus the committed request and stage clocks."""

from collections import defaultdict
from math import isclose, isfinite


def replay(rows):
    """Read topologically ordered events. Release times cover external clocks only."""
    ends, path, seen = {}, {}, set()
    for event in rows:
        key, duration = event["id"], event["ms"]
        if key in seen or not isfinite(duration) or duration < 0:
            raise ValueError("duplicate event or invalid service")
        seen.add(key)
        deps = event.get("deps", ())
        if any(d not in ends for d in deps):
            raise ValueError("event requires an earlier dependency")
        parent = max(deps, key=ends.get, default=None)
        release = event.get("release", 0.)
        if not isfinite(release) or release < 0:
            raise ValueError("invalid release")
        path[key] = parent if ends.get(parent, 0.) >= release else None
        start = max(release, ends.get(parent, 0.))
        ends[key] = start + duration
        event.update(start_ms=start, end_ms=ends[key])
    tip = max(ends, key=ends.get, default=None)
    total = ends.get(tip, 0.)
    chain = []
    while tip is not None:
        chain.append(tip)
        tip = path[tip]
    return dict(events=rows, ms=total, critical_path=chain[::-1])


def lower_events(steps, inventory, cfg, stats):
    """One charged owner per launch. Concurrent projections close at a join."""
    rows, prior = [], []
    base = sum(x.op.ms for x in steps)
    i = 0
    while i < len(steps):
        head = steps[i]
        stop = i + 1
        fork = head.detail.get("fork")
        if fork is not None:
            while stop < len(steps) and steps[stop].detail.get("fork") == fork:
                stop += 1
        terminals = []
        overhead = 0.
        for j in range(i, stop):
            x = steps[j]
            if inventory:
                for key in x.detail["writes"]:
                    tensor = inventory.table[key]
                    if tensor["kind"] != "activation" or tensor["alias"]:
                        continue
                    duration = cfg.allocate_us / 1000
                    rows.append(dict(id="alloc/" + key, ms=duration, deps=prior,
                                     bytes=tensor["allocation"], kind="allocation", stage=x.stage))
                    overhead += duration
                    prior = [rows[-1]["id"]]
            if x.demand and cfg.launch_us:
                duration = cfg.launch_us / 1000
                rows.append(dict(id=f"launch/{j}", ms=duration, deps=prior,
                                 kind="launch", stage=x.stage))
                overhead += duration
                prior = [rows[-1]["id"]]
        for j in range(i, stop):
            x = steps[j]
            key = f"k/{j}/{x.op.name}"
            x.detail["event_id"] = key
            duration = x.op.ms
            deps = prior
            if fork is not None:
                # Only dependencies in this group can delay a branch start.
                offset = x.detail["fork_start_ms"]
                duration = x.detail["fork_end_ms"] - offset
                if offset > 0:
                    parent = next((k for k in range(i, j)
                                   if isclose(steps[k].detail["fork_end_ms"], offset, abs_tol=1e-12)), None)
                    if parent is None:
                        raise ValueError("unowned fork wait")
                    deps = [steps[parent].detail["event_id"]]
            rows.append(dict(id=key, deps=deps, stage=x.stage, layer=x.layer, ms=duration,
                             kind="transfer" if x.op.local or x.op.remote else "kernel",
                             replaces=[f"{j}/{n}" for n in x.origin],
                             attributed_ms=x.op.ms, hbm_bytes=x.op.hbm,
                             wire_bytes=x.detail.get("wire_bytes", 0)))
            terminals.append(key)
        if cfg.mode == "charge" and overhead:
            head.detail["ownership_ms"] = overhead
            head.op = head.op._replace(ms=head.op.ms + overhead)
        prior = terminals
        i = stop
    result = replay(rows)
    if not isclose(sum(e["ms"] for e in rows if e["kind"] in ("launch", "allocation")) + base,
                   result["ms"], abs_tol=1e-8):
        raise ValueError("event bill does not close")
    result.update(mode=cfg.mode, replaced_ms=base, charged=cfg.mode == "charge")
    stats.update(event_count=len(rows), projected_ms=result["ms"],
                 ownership_delta_ms=result["ms"] - base if cfg.mode == "charge" else 0.)
    return result


def attach(result, options, cfg):
    """Stage and token clocks are authoritative. Nested event IDs are scoped by submission."""
    rows, ledger = [], {}
    owners = defaultdict(list)
    if hasattr(result, "stages"):
        from ifsim.serving.client import request_samples
        traces = (result.execution or {}).get("integrated_trace", ())
        prior = []
        for i, trace in enumerate(traces):
            scope = f"phase/{i}"
            if "ledger" not in trace:
                continue
            ledger[scope] = trace["ledger"]
            rows.append(dict(id=scope, kind=trace["phase"], deps=prior,
                             ms=trace["summary"]["ms"] * trace.get("weight", 1)))
            prior = [scope]
        requests = request_samples(result, options.get("output", 128))
        target = result.extensions
    else:
        requests = getattr(result, "requests", ())
        target = result.metrics
        for i, r in enumerate(getattr(result, "timeline", ())):
            scope = f"batch/{i}"
            if r.get("integrated_trace", {}).get("ledger"):
                ledger[scope] = r["integrated_trace"]["ledger"]
            pipeline = r.get("pipeline") or {}
            stages = pipeline.get("events") or [r]
            prior = []
            for j, e in enumerate(stages):
                if "start_ms" not in e or "end_ms" not in e:
                    continue
                key = scope + f"/stage/{j}"
                rows.append(dict(id=key, deps=prior, scope=scope, stage=j,
                                 release=e["start_ms"], ms=e["end_ms"] - e["start_ms"],
                                 kind=r.get("kind", "stage"), queue_ms=e.get("wait_ms", 0)))
                prior = [key]
            if prior:
                for lane in r.get("lanes", ()):
                    if lane.get("emit"):
                        owners[lane["id"]].append((r["end_ms"], prior[0]))
    main = replay(rows)
    by_end = defaultdict(list)
    for r in rows:
        by_end[round(r["end_ms"], 10)].append(r["id"])
    for i, request in enumerate(requests):
        scope = key = f"request/{i}"
        arrival = request.get("arrival_ms", 0.)
        rows.append(dict(id=key, kind="arrival", ms=0., release=arrival))
        for j, end in enumerate(request.get("token_ms", ())):
            available = by_end.get(round(end, 10), ())
            parent = next((n for t, n in owners.get(request.get("id"), ()) if abs(t-end)<1e-9), None)
            source = parent or (available[-1] if available else None)
            commit = scope + f"/token/{j}"
            rows.append(dict(id=commit, kind="commit", deps=[key] + ([source] if source else []),
                             ms=0., release=0. if source else end, request=request.get("id", i),
                             token=j, external=source is None))
            key = commit
    data = replay(rows)
    data.update(mode=cfg.mode, submissions=ledger, device_ms=main["ms"])
    target["event_ledger"] = data
