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
        release = event.get("release", 0.0)
        if not isfinite(release) or release < 0:
            raise ValueError("invalid release")
        path[key] = parent if ends.get(parent, 0.0) >= release else None
        start = max(release, ends.get(parent, 0.0))
        ends[key] = start + duration
        event.update(start_ms=start, end_ms=ends[key])
    tip = max(ends, key=ends.get, default=None)
    total = ends.get(tip, 0.0)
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
        overhead = 0.0
        for j in range(i, stop):
            x = steps[j]
            if inventory:
                for key in x.detail["writes"]:
                    tensor = inventory.table[key]
                    if tensor["kind"] != "activation" or tensor["alias"]:
                        continue
                    duration = cfg.allocate_us / 1000
                    rows.append(
                        dict(
                            id="alloc/" + key,
                            ms=duration,
                            deps=prior,
                            bytes=tensor["allocation"],
                            kind="allocation",
                            stage=x.stage,
                        )
                    )
                    overhead += duration
                    prior = [rows[-1]["id"]]
            if x.demand and cfg.launch_us:
                duration = cfg.launch_us / 1000
                rows.append(
                    dict(
                        id=f"launch/{j}",
                        ms=duration,
                        deps=prior,
                        kind="launch",
                        stage=x.stage,
                    )
                )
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
                    parent = next(
                        (
                            k
                            for k in range(i, j)
                            if isclose(
                                steps[k].detail["fork_end_ms"], offset, abs_tol=1e-12
                            )
                        ),
                        None,
                    )
                    if parent is None:
                        raise ValueError("unowned fork wait")
                    deps = [steps[parent].detail["event_id"]]
            rows.append(
                dict(
                    id=key,
                    deps=deps,
                    stage=x.stage,
                    layer=x.layer,
                    ms=duration,
                    kind="transfer" if x.op.local or x.op.remote else "kernel",
                    replaces=[f"{j}/{n}" for n in x.origin],
                    attributed_ms=x.op.ms,
                    hbm_bytes=x.op.hbm,
                    wire_bytes=x.detail.get("wire_bytes", 0),
                )
            )
            terminals.append(key)
        if cfg.mode == "charge" and overhead:
            head.detail["ownership_ms"] = overhead
            head.op = head.op._replace(ms=head.op.ms + overhead)
        prior = terminals
        i = stop
    result = replay(rows)
    if not isclose(
        sum(e["ms"] for e in rows if e["kind"] in ("launch", "allocation")) + base,
        result["ms"],
        abs_tol=1e-8,
    ):
        raise ValueError("event bill does not close")
    result.update(mode=cfg.mode, replaced_ms=base, charged=cfg.mode == "charge")
    stats.update(
        event_count=len(rows),
        projected_ms=result["ms"],
        ownership_delta_ms=result["ms"] - base if cfg.mode == "charge" else 0.0,
    )
    return result


def late_kernels(program, work):
    """Join already priced cache and request-specific kernels at their stage cuts.

    These kernels own their setup in the serving model. We only change edges
    here, preserving both the shadow bill and the actual device charge.
    """
    trace = program.breakdown
    if not trace or "ledger" not in trace:
        return
    ledger = trace["ledger"]
    events = ledger["events"]
    cuts = defaultdict(list)
    for i, k in enumerate(trace["kernels"]):
        if "event_id" in k:
            continue
        stage, layer = k["stage"], k["layer"]
        if k["name"] == "prefix_fill":
            cut = next(
                (j for j, e in enumerate(events) if e["stage"] > stage), len(events)
            )
        elif layer < 0:
            cut = next(
                (j for j, e in enumerate(events) if e["stage"] >= stage), len(events)
            )
        else:
            cut = max(
                (
                    j + 1
                    for j, e in enumerate(events)
                    if e["stage"] == stage and e.get("layer") == layer
                ),
                default=None,
            )
            if cut is None:
                cut = next(
                    (j for j, e in enumerate(events) if e["stage"] > stage), len(events)
                )
        key = k["event_id"] = f"late/{i}/{k['name']}"
        cuts[cut].append(
            dict(
                id=key,
                kind="kernel",
                stage=stage,
                layer=layer,
                ms=k["ms"],
                replaces=[key],
                attributed_ms=k["ms"],
                hbm_bytes=k["hbm_bytes"],
                wire_bytes=k.get("local_bytes",0)+k.get("remote_bytes",0),
            )
        )
    if not cuts:
        return
    ordered = []
    frontier = {}
    gate = None
    for i in range(len(events) + 1):
        for k in cuts.get(i, ()):
            k["deps"] = list(frontier)
            ordered.append(k)
            gate = k["id"]
            frontier = {gate: None}
            ledger["replaced_ms"] += k["ms"]
        if i < len(events):
            e = events[i]
            if gate and gate not in e["deps"]:
                e["deps"] = [*e["deps"], gate]
            for d in e["deps"]:
                frontier.pop(d, None)
            frontier[e["id"]] = None
            ordered.append(e)
    ledger.update(replay(ordered))
    for key, value in (("event_count", len(ordered)), ("projected_ms", ledger["ms"])):
        work["integrated_" + key] = trace["summary"][key] = value


def static_events(result, options, ledger, rows):
    """Build the device clock before comparing it with client observations."""
    from ifsim.serving.client import request_samples
    from ifsim.validation.attribution import schedule

    execution = result.execution or {}
    traces = execution.get("integrated_trace", ())
    ext = result.extensions
    submissions = execution.get("submissions", ())
    n = options.get("output", 128)
    requests = request_samples(result, n)
    device_start = ext.get("client", {}).get("first_ready_ms", 0.0)
    prior = []
    if device_start:
        rows.append(dict(id="ingress", ms=device_start, kind="ingress"))
        prior = ["ingress"]
    pre, dec = [], []
    for i, trace in enumerate(traces):
        scope = f"phase/{i}"
        if "ledger" not in trace:
            continue
        ledger[scope] = trace["ledger"]
        item = (
            scope,
            trace["summary"]["ms"],
            trace.get("weight", 1),
            submissions[i]["overhead_ms"] if submissions else 0.0,
        )
        (dec if trace["phase"] == "decode" else pre).append(item)
    pp = ext.get("pipeline", {})
    spec = ext.get("speculation", {})
    output = ext.get("output_path", {})
    if pp.get("token_ms"):
        # The microbatch timeline replaces the full-batch reference.
        ends = {}
        last_stage, last_micro = {}, {}
        counts = defaultdict(int)
        for j, e in enumerate(pp.get("events", ())):
            if "micro" not in e or "stage" not in e:
                continue
            key = f"pipeline/{j}"
            m, k = e["micro"], e["stage"]
            deps = list(
                dict.fromkeys([*prior, *last_stage.get(k, ()), *last_micro.get(m, ())])
            )
            rows.append(
                dict(
                    id=key,
                    kind="pipeline",
                    deps=deps,
                    stage=k,
                    ms=e["end_ms"] - e["start_ms"],
                    release=device_start + e["start_ms"],
                )
            )
            last_stage[k] = last_micro[m] = [key]
            if "token" in e:
                ends[m, e["token"]] = key
            for idx, count in e.get("emit", {}).items():
                for _ in range(count):
                    ends[idx, counts[idx]] = key
                    counts[idx] += 1
        if "draft_prefill_ms" in pp:
            deps = list(dict.fromkeys(ends.values()))
            last = 0.0
            for token, t in enumerate(spec.get("expected_release_ms", ()), 1):
                key = f"verify/{token}"
                rows.append(
                    dict(id=key, kind="verification", ms=max(t - last, 0), deps=deps)
                )
                for idx in range(len(pp["token_ms"])):
                    ends[idx, token] = key
                deps = [key]
                last = t
        weights = pp.get("token_weights", pp["batches"])
        micros = [i for i, w in enumerate(weights) for _ in range(w)]
        owners = {
            (i, j): ends.get((micros[i % len(micros)], j))
            for i in range(len(requests))
            for j in range(n)
        }
        return requests, owners, "microbatches"

    extra = schedule(result)

    def adjustments(phase):
        costs = extra.get(phase, {}).get("additional_ms", {})
        return {
            k: v
            for k, v in costs.items()
            if k not in ("client", "cuda_submit", "output_path") and abs(v) > 1e-16
        }

    def serial(key, kind, duration, **detail):
        nonlocal prior
        if duration < -1e-10:
            raise ValueError("negative service in static event clock")
        rows.append(
            dict(id=key, kind=kind, deps=prior, ms=max(0.0, duration), **detail)
        )
        prior = [key]

    def submit(scope, duration, overhead, phase):
        if overhead:
            serial(scope + "/cuda", "cuda_submit", overhead)
        serial(scope, phase, duration)

    for name, v in adjustments("prefill").items():
        if v >= 0:
            serial(f"extension/{name}", name, v)
    for scope, duration, _, overhead in pre:
        submit(scope, duration, overhead, "prefill")
    owners = {0: prior[0]} if prior else {}
    mode = (
        "exact"
        if execution.get("integrated_exact_decode", options.get("exact_decode"))
        else "mean"
    )
    releases = spec.get("expected_release_ms")
    if releases is not None:
        mode = "speculative"
        for j, t in enumerate(releases, 1):
            serial(f"verify/{j}", "verification", t - (releases[j - 2] if j > 1 else 0))
            owners[j] = prior[0]
    else:
        additions = adjustments("decode")
        for j in range(1, n):
            if not dec:
                break
            if mode == "exact" and len(dec) == n - 1:
                scope, duration, _, overhead = dec[j - 1]
            else:
                # The legacy midpoint policy spreads the weighted price evenly.
                scope = f"mean/{j}"
                duration = sum(v * w for _, v, w, _ in dec) / (n - 1)
                overhead = sum(v * w for _, _, w, v in dec) / (n - 1)
            submit(scope, duration, overhead, "decode")
            for name, v in additions.items():
                if v > 0:
                    serial(f"extension/{name}/{j}", name, v)
            owners[j] = prior[0]
    if output.get("visible_ms"):
        # Server and delivery queues can advance while the next token runs.
        # Do not serialize them onto the device critical path.
        times = {e["id"]: e["end_ms"] for e in replay(rows)["events"]}
        for j, (server, visible) in enumerate(
            zip(output["server_ms"], output["visible_ms"], strict=True)
        ):
            if j not in owners:
                continue
            key = owners[j]
            delay = device_start + server - times[key]
            if delay < -1e-9:
                continue
            rows.append(
                dict(id=f"sample/{j}", kind="sampling", ms=max(delay, 0.0), deps=[key])
            )
            rows.append(
                dict(
                    id=f"delivery/{j}",
                    kind="delivery",
                    ms=visible - server,
                    deps=[f"sample/{j}"],
                )
            )
            owners[j] = f"delivery/{j}"
    return (
        requests,
        {(i, j): v for i in range(len(requests)) for j, v in owners.items()},
        mode,
    )


def batch_traces(scope, row):
    """Microbatch launches replace the unsplit reference price."""
    group = (row.get("pipeline") or {}).get("micro_traces")
    if group:
        return {f"{scope}/micro/{i}": t for i, t in enumerate(group)}
    return {scope: row["integrated_trace"]} if row.get("integrated_trace") else {}


def micro_events(rows, owners, scope, r, pipeline):
    # Draining rounds store relative clocks. Distinct stages may overlap.
    offset = max(0.0, r["end_ms"] - pipeline["ms"])
    busy, chain = {}, {}
    for j, e in enumerate(pipeline["events"]):
        m, k = e["micro"], e["stage"]
        key = f"{scope}/micro/{m}/stage/{k}"
        deps = list(dict.fromkeys([*chain.get(m, ()), *busy.get(k, ())]))
        rows.append(
            dict(
                id=key,
                kind="pipeline",
                stage=k,
                scope=scope,
                deps=deps,
                release=offset,
                queue_ms=e["wait_ms"],
                ms=e["end_ms"] - e["start_ms"],
            )
        )
        chain[m] = busy[k] = [key]
    emitted = {lane["id"] for lane in r["lanes"] if lane.get("emit")}
    for m, group in enumerate(pipeline["groups"]):
        for rid in group:
            if rid in emitted:
                t = offset + pipeline["release_ms"][rid]
                owners[r.get("seed"), rid][round(t, 9)] = chain[m][0]


def attach(result, options, cfg):
    """Stage and token clocks are authoritative. Event IDs are scoped by submission."""
    rows, ledger = [], {}
    owners = defaultdict(dict)
    static = hasattr(result, "stages")
    clock_mode = "dynamic"
    if static:
        requests, fixed, clock_mode = static_events(result, options, ledger, rows)
        target = result.extensions
    else:
        requests = getattr(result, "requests", ())
        target = result.metrics
        for i, r in enumerate(getattr(result, "timeline", ())):
            scope = f"batch/{i}"
            for key, t in batch_traces(scope, r).items():
                if t.get("ledger"):
                    ledger[key] = t["ledger"]
            pipeline = r.get("pipeline") or {}
            if pipeline.get("groups") and pipeline.get("release_ms"):
                micro_events(rows, owners, scope, r, pipeline)
                continue
            stages = pipeline.get("events") or [r]
            prior = []
            for j, e in enumerate(stages):
                if "start_ms" not in e or "end_ms" not in e:
                    continue
                key = scope + f"/stage/{j}"
                rows.append(
                    dict(
                        id=key,
                        deps=prior,
                        scope=scope,
                        stage=j,
                        release=e["start_ms"],
                        ms=e["end_ms"] - e["start_ms"],
                        kind=r.get("kind", "stage"),
                        queue_ms=e.get("wait_ms", 0),
                    )
                )
                prior = [key]
            if prior:
                ids = [lane["id"] for lane in r.get("lanes", ()) if lane.get("emit")]
                ids.extend(r.get("ids", ()))
                for rid in ids:
                    owners[r.get("seed"), rid][round(r["end_ms"], 9)] = prior[0]
    main = replay(rows)
    for i, request in enumerate(requests):
        scope = key = f"request/{i}"
        arrival = request.get("arrival_ms", 0.0)
        rows.append(dict(id=key, kind="arrival", ms=0.0, release=arrival))
        visible = request.get("token_ms", ())
        for j, end in enumerate(visible):
            device = request.get("device_token_ms", visible)[j]
            who = request.get("seed"), request.get("id")
            source = fixed.get((i, j)) if static else owners[who].get(round(device, 9))
            if source and end > device:
                delivery = scope + f"/delivery/{j}"
                rows.append(
                    dict(
                        id=delivery,
                        kind="delivery",
                        ms=end - device,
                        deps=[source],
                        device_ms=device,
                    )
                )
                source = delivery
            commit = scope + f"/token/{j}"
            rows.append(
                dict(
                    id=commit,
                    kind="commit",
                    deps=[key] + ([source] if source else []),
                    ms=0.0,
                    release=0.0 if source else end,
                    request=request.get("id", i),
                    token=j,
                    seed=request.get("seed"),
                    external=source is None,
                )
            )
            key = commit
    data = replay(rows)
    data.update(
        mode=cfg.mode, submissions=ledger, device_ms=main["ms"], clock_mode=clock_mode
    )
    target["event_ledger"] = data
