"""End-to-end invariants reconstructed from public, committed traces."""

from dataclasses import dataclass, replace
from itertools import pairwise
from math import isfinite
from .billing import memory, reconcile, same, tokens, volume


@dataclass(frozen=True)
class Contract:
    strict: bool = True

    def __post_init__(self):
        if type(self.strict) is not bool:
            raise ValueError("contract strict must be boolean")


def traced(options):
    """Retain the timelines on a copy, keeping the user's configuration immutable."""
    out = dict(options)
    for key in ("traffic", "pd", "prefix_cache"):
        data = out.get(key)
        if data is not None:
            out[key] = (
                dict(data, trace=True)
                if isinstance(data, dict)
                else replace(data, trace=True)
            )
    return out


def peak(result):
    """Reconstruct high-water marks from component sums, not round totals."""
    m = getattr(result, "metrics", {})
    if hasattr(result, "stages"):
        target = max(s.total for s in result.stages)
        rows = (result.execution or {}).get("integrated_memory", ())
    else:
        runs = m.get("runs", ())
        target = (
            getattr(result, "peak_bytes", None)
            or m.get("peak_bytes")
            or max((t.get("peak_bytes", 0) for t in runs), default=0)
        )
        rows = [v for e in result.timeline for v in e.get("integrated_memory", ())]
    totals = [
        v["logical_bytes"]
        + v["padding_bytes"]
        + v["extra_live_bytes"]
        + v["holes_bytes"]
        for v in rows
    ]
    computed = max(totals, default=0)
    draft = m.get("speculation", {})
    if draft.get("pool_cards"):
        computed = max(computed, draft.get("draft_reserved_bytes", 0))
    return dict(
        expected_bytes=target,
        reconstructed_bytes=computed,
        entries=len(totals),
        checked=bool(totals) and all(map(memory, rows)) and volume(target, computed),
    )


def submissions(result, ledger):
    """Verify nested graphs independently of the public request completions."""
    from ifsim.execution_engine.ownership import replay

    if hasattr(result, "stages"):
        traces = {
            f"phase/{i}": t
            for i, t in enumerate((result.execution or {}).get("integrated_trace", ()))
        }
    else:
        from ifsim.execution_engine.ownership import batch_traces

        traces = {
            key: t
            for i, r in enumerate(result.timeline)
            for key, t in batch_traces(f"batch/{i}", r).items()
        }
    graph = ledger.get("submissions", {})
    if not traces or set(traces) != set(graph):
        return None
    for scope, t in traces.items():
        g = graph[scope]
        e = [dict(v) for v in g["events"]]
        bill = replay(e)
        if any(
            not same(a["start_ms"], b["start_ms"]) or not same(a["end_ms"], b["end_ms"])
            for a, b in zip(e, g["events"], strict=True)
        ):
            return False
        if not same(bill["ms"], g["ms"]) or bill["critical_path"] != g["critical_path"]:
            return False
        table = {r["id"]: r for r in e if r["kind"] in ("kernel", "transfer")}
        overhead = sum(r["ms"] for r in e if r["kind"] in ("allocation", "launch"))
        if not (
            len(table) == len(t["kernels"])
            and same(g["replaced_ms"] + overhead, bill["ms"])
            and same(
                t["summary"]["ms"], bill["ms"] if g["charged"] else g["replaced_ms"]
            )
        ):
            return False
        for k in t["kernels"]:
            v = table.pop(k["event_id"])
            if not (
                same(k["ms"], v["attributed_ms"] + k.get("ownership_ms", 0))
                and volume(k["hbm_bytes"], v["hbm_bytes"])
                and k["stage"] == v["stage"]
            ):
                return False
    return True


def capture_run(x, options, row):
    """Check each complete replicate before the ensemble drops its trace."""
    from ifsim.planner.integration import current
    from ifsim.execution_engine.ownership import attach as attach_events

    cfg = current()
    if cfg and cfg.contract:
        attach_events(x, options, cfg.ledger)
        evidence = reconstruct(x, options)
        row["contract"] = dict(
            evidence, seed=row["seed"], duration_ms=row["elapsed_ms"]
        )


def pooled(result, mc):
    """The ensemble reports a ratio of totals. A single trace cannot validate it."""
    runs = mc["runs"]
    traces = [r.get("contract", {}) for r in runs]
    checks = {}
    for run, evidence in zip(runs, traces):
        k = f"seed/{run['seed']}"
        checks[k] = {"checked": "checked", "failed": "failed"}.get(
            evidence.get("status"), "missing"
        )
        if evidence and (
            evidence["seed"] != run["seed"]
            or not same(evidence["duration_ms"], run["elapsed_ms"])
        ):
            checks[k] = "failed"
    common = set.intersection(*(set(e.get("checks", {})) for e in traces))
    for key in sorted(common):
        if all(e["checks"][key] == "checked" for e in traces):
            checks[key] = "checked"
    count = sum(x.get("tokens", 0) for x in traces)
    seconds = sum(x["elapsed_ms"] for x in runs) / 1000
    peak_bytes = max(
        (e.get("memory", {}).get("reconstructed_bytes", 0) for e in traces), default=0
    )
    if all(traces):
        if "trace_seed" in mc:
            ok = (
                seconds > 0
                and same(count / seconds, mc["pooled_tps"])
                and same(result.output_tps, mc["pooled_tps"])
            )
            if hasattr(result, "peak_bytes"):
                ok &= volume(result.peak_bytes, peak_bytes)
        else:
            ok = (
                seconds > 0
                and same(
                    sum(r["good_tasks"] for r in runs) / seconds, mc["task_goodput_rps"]
                )
                and same(
                    sum(r["good_tokens"] for r in runs) / seconds,
                    mc["task_goodput_tps"],
                )
            )
        checks["contract.pooled"] = "checked" if ok else "failed"
    failed = [k for k, v in checks.items() if v == "failed"]
    missing = [k for k, v in checks.items() if v == "missing"]
    return dict(
        status="failed" if failed else "incomplete" if missing else "checked",
        checks=checks,
        failed=failed,
        missing=missing,
        requests=sum(e.get("requests", 0) for e in traces),
        tokens=count,
        external_commits=sum(e.get("external_commits", 0) for e in traces),
        event_end_ms=None,
        replicates=len(traces),
        elapsed_ms=seconds * 1000,
        memory=dict(
            reconstructed_bytes=peak_bytes,
            entries=sum(e.get("memory", {}).get("entries", 0) for e in traces),
            checked=all(e.get("memory", {}).get("checked") for e in traces),
        ),
    )


def resources(result):
    """Integrate every committed interval again, including imports and copies."""
    from collections import defaultdict

    data = result.metrics
    clock = data["resource_clock"]
    conf = data["integrated"]
    service = clock["service"]
    spans = []
    jobs = {}
    for window in conf["timeline"]["reservations"]:
        spans.append(
            (
                window["start_ms"],
                window["end_ms"],
                {window["resource"]: window["fraction"]},
            )
        )
    for key in ("copy", "import"):
        for i, m in enumerate(
            data["pipeline"]["copies" if key == "copy" else "imports"]
        ):
            jobs[f"{key}/{i}"] = m
    commits = 0
    for i, row in enumerate(result.timeline):
        for worker in row.get("draft", {}).get("workers", ()):
            for flow in worker["transfers"]:
                spans.extend(
                    (s["start"], s["end"], s["load"]) for s in flow.get("segments", ())
                )
        for event in row["pipeline"]["events"]:
            jobs[f"batch/{i}/stage/{event['stage']}"] = event
        for j, event in enumerate(row.get("draft", {}).get("passes", ())):
            if "segments" in event and "stage" in event:
                jobs[f"batch/{i}/draft/{j}"] = event
        commits += sum(
            row.get("speculation", {}).get(x["id"], {}).get("committed", 1)
            for x in row["lanes"]
            if x["emit"]
        )
    if jobs.keys() != service.keys() or clock["commits"] != commits:
        return False
    for key, event in jobs.items():
        total = 0.0
        bill = service[key]
        prev = bill["start_ms"]
        if not same(event["start_ms"], prev) or not same(
            event["end_ms"], bill["end_ms"]
        ):
            return False
        for part in event["segments"]:
            start, end, speed = part["start"], part["end"], part["speed"]
            if (
                start < prev - 1e-9
                or end > bill["end_ms"] + 1e-8
                or not 0 <= speed <= 1 + 1e-8
            ):
                return False
            total += (end - start) * speed
            spans.append((start, end, part["load"]))
            prev = end
        if not same(total, bill["service_ms"]):
            return False
    # Independent sweep with a single net change at each shared endpoint.
    edges = defaultdict(lambda: defaultdict(float))
    wire = defaultdict(float)
    rates = dict((conf.get("network") or {}).get("links", ()))
    for i, (start, end, load) in enumerate(spans):
        if not 0 <= start <= end or not isfinite(end):
            return False
        for resource, amount in load.items():
            if not 0 <= amount <= 1 + 1e-8:
                return False
            edges[resource][start] += amount
            edges[resource][end] -= amount
            if resource.startswith("path/") and i >= len(
                conf["timeline"]["reservations"]
            ):
                wire[resource] += (end - start) * amount * rates[resource[5:]] * 1e6
    if (
        edges.keys() != clock["peak_load"].keys()
        or wire.keys() != clock.get("path_bytes", {}).keys()
    ):
        return False
    for k, changes in edges.items():
        load = peak = 0.0
        for t in sorted(changes):
            load += changes[t]
            if not -1e-8 <= load <= 1 + 1e-8:
                return False
            peak = max(peak, load)
        if not same(load, 0.0) or not same(peak, clock["peak_load"][k]):
            return False
    return all(volume(clock["path_bytes"][k], v) for k, v in wire.items())


def reconstruct(result, options):
    """Return explicit evidence gaps. No missing trace is treated as a pass."""
    from ifsim.serving.client import request_samples
    from ifsim.execution_engine.ownership import replay

    static = hasattr(result, "stages")
    traffic = getattr(result, "traffic", None)
    data = result.extensions if static else result.metrics
    if data.get("monte_carlo", {}).get("runs"):
        return pooled(result, data["monte_carlo"])
    ledger = data.get("event_ledger", {})
    req = (
        request_samples(result, options.get("output", 128))
        if static
        else result.requests
    )
    obs = [r for r in req if r.get("token_ms")]
    checks = reconcile(result, options)

    def mark(k, ok):
        checks["contract." + k] = (
            "missing" if ok is None else "checked" if ok else "failed"
        )

    sample_count = sum(len(r["token_ms"]) for r in obs)
    mark(
        "requests",
        all(
            tokens(r) and all(b >= a - 1e-9 for a, b in pairwise(r["token_ms"]))
            for r in obs
        )
        if obs
        else None,
    )
    ids = [(r.get("seed"), r.get("id", i)) for i, r in enumerate(req)]
    mark("unique_ids", len(ids) == len(set(ids)))
    if not static:
        mark(
            "completion",
            all(
                r.get("status", "completed") != "completed"
                or r.get("cancelled")
                or r.get("output", len(r.get("token_ms", ())))
                == len(r.get("token_ms", ()))
                > 0
                for r in req
            ),
        )
    if traffic:
        rows = getattr(result, "tasks", req)
        mark(
            "population",
            all(
                t["arrivals"]
                == sum(
                    r["seed"] == t["seed"]
                    and traffic.warmup_ms <= r["arrival_ms"] < traffic.horizon
                    for r in rows
                )
                for t in data["runs"]
            ),
        )
    elif static and obs:
        wall = max(r["token_ms"][-1] for r in obs)
        mark("throughput", same(sample_count * 1000 / wall, result.output_tps))
    # A graph must re-create each individual commit, not just the final duration.
    external = 0
    end = None
    try:
        events = [dict(e) for e in ledger.get("events", ())]
        summary = replay(events)
        end = summary["ms"]
        consistent = (
            bool(events)
            and same(end, ledger["ms"])
            and all(
                same(a["end_ms"], b["end_ms"]) and same(a["start_ms"], b["start_ms"])
                for a, b in zip(events, ledger["events"], strict=True)
            )
        )
        commits = {e["id"]: e for e in events if e["kind"] == "commit"}
        external = sum(e["external"] for e in commits.values())
        consistent &= len(commits) == sample_count
        for i, r in enumerate(req):
            for j, t in enumerate(r.get("token_ms", ())):
                e = commits.get(f"request/{i}/token/{j}")
                consistent &= bool(
                    e
                    and same(t, e["end_ms"])
                    and e.get("seed") == r.get("seed")
                    and e["request"] == r.get("id", i)
                )
        mark("events", consistent if events else None)
        mark("ownership", True if not external else None)
        mark("submissions", submissions(result, ledger))
    except (KeyError, ValueError, TypeError):
        mark("events", False)
    mem = peak(result)
    mark("peak", mem["checked"] if mem["entries"] else None)
    if data.get("resource_clock"):
        try:
            mark("resources", resources(result))
        except (KeyError, ValueError, TypeError):
            mark("resources", False)
    spec = data.get("speculation", {})
    if spec.get("states"):
        mark(
            "speculation",
            all(
                not r.get("pending", 0)
                and r.get("proposed", 0)
                == r.get("verified", 0) + r.get("rolled_back", 0)
                for r in spec["states"].values()
            ),
        )
    for t in ("kernels", "residency", "attribution"):
        if checks.get("integrated." + t) != "checked":
            mark(t, None)
    failed = [k for k, v in checks.items() if v == "failed"]
    missing = [k for k, v in checks.items() if v == "missing"]
    return dict(
        status="failed" if failed else "incomplete" if missing else "checked",
        checks=checks,
        failed=failed,
        missing=missing,
        requests=len(req),
        tokens=sample_count,
        event_end_ms=end,
        external_commits=external,
        memory=mem,
    )


def attach(result, options, cfg):
    from ifsim.serving.schedule import Incompatible

    output = result.metrics if hasattr(result, "metrics") else result.extensions
    evidence = reconstruct(result, options)
    output["contract"] = evidence
    if evidence["status"] != "checked" and cfg.strict:
        raise Incompatible(
            "unverified contract: "
            + ", ".join(evidence["failed"] + evidence["missing"])
        )
    return evidence["status"] == "checked"
