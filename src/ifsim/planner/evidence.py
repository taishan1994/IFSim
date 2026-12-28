"""Evidence from committed batches, never from speculative quotes."""

from collections import Counter


def service_evidence(result, ext, execution, timeline, policy):
    """Visible delays and physical spans. Never sum per-batch peaks as allocations."""
    if policy and policy.host:
        requests = getattr(result, "requests", None) or ext.get("client", {}).get(
            "requests", ()
        )
        for item in requests:
            visible = item.get("token_ms") or ()
            device = item.get("device_token_ms") or ()
            # Maximum lag measures client visibility without summing overlapping delays.
            lag = max((t - d for t, d in zip(visible, device)), default=0)
            for phase, duration in (
                ("ingress", item.get("ingress_ms")),
                ("delivery", lag),
            ):
                if duration and duration > 0:
                    yield dict(
                        capability="host",
                        phase=phase,
                        work=duration,
                        unit="ms",
                        charged=True,
                        requests=[item["id"]],
                        seed=item.get("seed"),
                        worker=item.get("worker", item.get("replica", 0)),
                    )
    if policy and policy.arena and (policy.arena.allocations or policy.arena.leases):
        for index, batch in enumerate(timeline or [execution]):
            for record in batch.get("integrated_memory") or ():
                span = record.get("extra_extent_bytes", 0)
                if span:
                    yield dict(
                        capability="arena",
                        phase=batch.get("kind"),
                        work=span,
                        stage=record.get("stage"),
                        rank=record.get("rank"),
                        scope=f"batch/{index}" if timeline else "static",
                        unit="bytes",
                        charged=True,
                        seed=batch.get("seed"),
                        requests=batch.get("ids")
                        or [x["id"] for x in batch.get("lanes", ())],
                        worker=batch.get("worker", batch.get("replica", 0)),
                    )


def collect(result, ext, execution, policy=None):
    rows = []
    ledger = ext.get("event_ledger", {})
    timeline = getattr(result, "timeline", ()) or ()
    rows.extend(service_evidence(result, ext, execution, timeline, policy))
    for scope, submission in ledger.get("submissions", {}).items():
        index = int(scope.split("/")[1])
        batch = (
            timeline[index]
            if scope.startswith("batch/") and index < len(timeline)
            else {}
        )
        traces = execution.get("integrated_trace", ())
        trace = (
            traces[index]
            if scope.startswith("phase/") and index < len(traces)
            else batch.get("integrated_trace") or {}
        )
        lanes = batch.get("lanes", ())
        ids = batch.get("ids") or [x["id"] for x in lanes]
        kinds = {x["decode"] for x in lanes}
        phase = (
            ("mixed" if len(kinds) > 1 else "decode" if True in kinds else "prefill")
            if lanes
            else (trace.get("phase") or batch.get("kind"))
        )
        tags = dict(
            scope=scope,
            requests=list(ids),
            phase=phase,
            seed=batch.get("seed"),
            worker=batch.get("worker", batch.get("replica", 0)),
        )
        counters = Counter()
        for event in submission["events"]:
            counters[event.get("kind", "kernel"), event.get("stage")] += event["ms"]
        for (kind, stage), ms in counters.items():
            if ms:
                rows.append(
                    dict(
                        tags,
                        capability=kind,
                        stage=stage,
                        work=ms,
                        unit="ms",
                        charged=ledger.get("mode") == "charge",
                    )
                )
        if "/micro/" in scope:
            trace = batch["pipeline"]["micro_traces"][int(scope.split("/")[-1])]
        stats = trace.get("summary") or batch.get("integrated") or {}
        if counters:
            rows.append(
                dict(
                    tags,
                    capability="ledger",
                    work=sum(counters.values()),
                    unit="ms",
                    charged=ledger.get("mode") == "charge"
                    and any(
                        k in ("launch", "allocation") and v > 0
                        for (k, _), v in counters.items()
                    ),
                )
            )
        for key, field in dict(
            fusion="fusions",
            transactions="transaction_bytes",
            operators="operator_kernels",
            access="access_kernels",
            network="wire_bytes",
            buffering="pipeline_kernels",
            joint="joint_launches",
            paths="path_bytes",
        ).items():
            if stats.get(field):
                rows.append(
                    dict(
                        tags,
                        capability=key,
                        work=stats[field],
                        unit=field,
                        charged=True,
                    )
                )
    for batch in timeline:
        if batch.get("microbatch_cap"):
            ids = batch.get("ids") or [lane["id"] for lane in batch["lanes"]]
            rows.append(
                dict(
                    capability="pipeline",
                    charged=True,
                    work=len(ids),
                    unit="requests",
                    requests=ids,
                    worker=batch.get("worker", batch.get("replica", 0)),
                    cap=batch["microbatch_cap"],
                    seed=batch.get("seed"),
                )
            )
        for kind in ("snapshot_save", "snapshot_restore"):
            ms = (batch.get("ops_ms") or {}).get(kind)
            if ms:
                rows.append(
                    dict(
                        capability="snapshots",
                        operation=kind,
                        unit="ms",
                        work=ms,
                        requests=batch.get("ids", []),
                        phase=batch.get("kind"),
                        worker=batch.get("worker"),
                        seed=batch.get("seed"),
                        charged=True,
                    )
                )
    for event in ext.get("inputs", {}).get("events", ()):
        for field, work in (
            ("vision", event["image_count"]),
            ("lora", sum(event["adapter_rows"].values())),
            ("inputs", event["ms"]),
        ):
            if work:
                rows.append(
                    dict(
                        capability=field,
                        worker=event["worker"],
                        requests=event["owners"][field],
                        phase=event["phase"],
                        seed=event.get("seed"),
                        work=work,
                        charged=True,
                    )
                )
    for event in ext.get("dynamic_events", ()):
        for key in ("formats", "locality", "graph", "network"):
            if key in event:
                detail = event[key]
                ms = (
                    detail["ms"]
                    if isinstance(detail, dict)
                    else sum(x["ms"] * x.get("count", 1) for x in detail)
                )
                if ms:
                    rows.append(
                        dict(
                            capability=key,
                            requests=event["ids"],
                            phase=event["phase"],
                            unit="ms",
                            work=ms,
                            worker=event["worker"],
                            seed=event.get("seed"),
                            charged=True,
                        )
                    )
        for link, amount in event.get("network", {}).get("link_bytes", {}).items():
            rows.append(
                dict(
                    capability="paths",
                    link=link,
                    work=amount,
                    charged=True,
                    requests=event["ids"],
                    worker=event["worker"],
                    seed=event.get("seed"),
                    phase=event["phase"],
                )
            )
    for run in ext.get("runs") or [ext]:
        spec = run.get("speculation") or {}
        for step in spec.get("verify", ()):
            if isinstance(step, dict) and step.get("verify_ms", 0) > 0:
                rows.append(
                    dict(
                        capability="speculation",
                        phase="decode",
                        unit="ms",
                        work=step["verify_ms"],
                        seed=run.get("seed", spec.get("seed")),
                        charged=True,
                    )
                )
        paths = spec.get("paths") or {}
        for req, path in paths.items() if isinstance(paths, dict) else ():
            for step in path:
                if step.get("rows", 0) > 1:
                    rows.append(
                        dict(
                            capability="speculation",
                            requests=[req],
                            work=step["rows"],
                            seed=run.get("seed", spec.get("seed")),
                            charged=True,
                            accepted=step["accepted"],
                            discarded=step["discarded"],
                        )
                    )
        for link, amount in (run.get("path_bytes") or {}).items():
            if amount:
                rows.append(
                    dict(
                        capability="paths",
                        link=link,
                        seed=run.get("seed"),
                        work=amount,
                        charged=True,
                    )
                )
    return rows


def missing(report, rules, seeds=()):
    for rule in rules:
        if "seed" in rule or not seeds:
            yield from check(report, [rule])
        else:
            for seed in seeds:
                for item in check(report, [dict(rule, seed=seed)]):
                    yield item + f"/seed={seed}"


def check(report, rules):
    for rule in rules:
        match = dict(rule)
        level = match.pop("level", "charged")
        name = match["capability"]
        if level not in ("charged", "observed", "checked"):
            raise ValueError("evidence level")
        rid = match.pop("request", None)
        if not any(
            (rid is None or rid in row.get("requests", ()))
            and (level == "observed" or row["charged"])
            and (level != "checked" or "contract" in report["applied"])
            and all(row.get(k) == v for k, v in match.items())
            for row in report["evidence"]
        ):
            yield name + "@" + level
