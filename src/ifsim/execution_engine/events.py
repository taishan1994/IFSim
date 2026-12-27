"""One replay graph with dependency, release and fair-resource constraints."""

from .graph import replay_schedule
from collections import Counter
from math import isclose


def replay(nodes):
    expanded = []
    work = Counter()
    ids = set()
    clocks = {}
    previous = 0
    for t in sorted(set(n.get("release", 0) for n in nodes if n.get("release", 0) > 0)):
        clocks[t] = f"@release/{len(clocks)}"
        expanded.append(dict(id=clocks[t], ms=t - previous, stream="@clock"))
        previous = t
    for n in nodes:
        key = n["id"]
        if key in ids:
            raise ValueError("duplicate event")
        ids.add(key)
        release = n.get("release", 0)
        if release < 0:
            raise ValueError("negative release")
        deps = list(n.get("deps", ()))
        if release:
            deps.append(clocks[release])
        expanded.append(dict(n, deps=deps))
        for k, v in n.get("load", {}).items():
            work[k] += v * n["ms"]
    segments = []
    r = replay_schedule(expanded, segments)
    r["segments"] = segments
    ledger = {n["id"]: n for n in nodes}
    for key, e in r["events"].items():
        if key in ledger:
            e["service_ms"] = ledger[key]["ms"]
            e["contention_ms"] = max(0, e["elapsed_ms"] - e["service_ms"])
    path = r["critical_path"]
    closure = sum(r["events"][k]["elapsed_ms"] for k in path)
    if not isclose(closure, r["ms"], abs_tol=1e-8):
        raise ValueError("critical path mismatch")
    return dict(
        r,
        nodes=nodes,
        critical_ms=closure,
        resource_bound_ms=max(work.values(), default=0),
    )


def trace(result, options, phase):
    nodes = []
    if hasattr(result, "stages"):
        subs = (result.execution or {}).get("submissions", [])
        rows = [x for x in subs if x["batch"][0] == phase and x.get("program")]
        if rows:
            for j, sub in enumerate(rows):
                weight = sub.get("weight", 1)
                for i, x in enumerate(sub["program"]):
                    if x["isolated_ms"] * weight > 0:
                        nodes.append(
                            dict(
                                id=f"{j}/{i}/{x['op']}",
                                ms=x["isolated_ms"] * weight,
                                stage=x["stage"],
                                stream="serial",
                            )
                        )
                if sub["overhead_ms"] * weight > 0:
                    nodes.append(
                        dict(
                            id=f"submit/{j}",
                            ms=sub["overhead_ms"] * weight,
                            stream="serial",
                        )
                    )
            return nodes
        ledger = result.prefill_ms if phase == "prefill" else result.decode_ms
        if any(v < 0 for v in ledger.values()):
            raise ValueError("supply explicit events for signed phase corrections")
        return [dict(id=k, ms=v, stream="serial") for k, v in ledger.items() if v]
    for i, row in enumerate(result.timeline):
        pp = row.get("pipeline", {}).get("events", [])
        if pp:
            last = []
            for x in pp:
                key = f"{i}/stage/{x['stage']}"
                duration = x["end_ms"] - x["start_ms"]
                if duration > 0:
                    nodes.append(
                        dict(
                            id=key,
                            release=x["start_ms"],
                            ms=duration,
                            deps=last,
                            stage=x["stage"],
                        )
                    )
                    last = [key]
        elif "ops_ms" in row:
            ops = row["ops_ms"]
            service = sum(ops.values())
            if not service:
                continue
            if any(v < 0 for v in ops.values()):
                raise ValueError("signed phase corrections")
            for k, v in ops.items():
                if v > 0:
                    nodes.append(
                        dict(
                            id=f"{i}/{k}",
                            stream=f"round/{i}",
                            release=row["start_ms"]
                            if not nodes or nodes[-1].get("stream") != f"round/{i}"
                            else 0,
                            ms=v * (row["end_ms"] - row["start_ms"]) / service,
                        )
                    )
        else:
            raise ValueError("provide explicit nodes for this timeline")
    return nodes


def events(
    result,
    model,
    options,
    reports,
    *,
    nodes=None,
    source="planner",
    phase="prefill",
    extra=(),
):
    if phase not in ("prefill", "decode"):
        raise ValueError("phase")
    if nodes is None:
        if source == "planner":
            nodes = trace(result, options, phase)
        elif source == "branches":
            nodes = reports["branches"]["graph"]
        elif source == "fusion":
            nodes = [
                dict(id=i, ms=x["ms"], stream="serial")
                for i, x in enumerate(reports["fusion"]["groups"])
            ]
        else:
            raise ValueError("unknown graph source")
    return replay([*nodes, *extra])
