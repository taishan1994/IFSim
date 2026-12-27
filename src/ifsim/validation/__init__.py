"""Analytical checks on the representative Planner trace."""

from collections import Counter, defaultdict
from math import isclose, isfinite


def audit(result):
    """Check completion, causal dependencies, interval budgets and service."""
    edges = defaultdict(Counter)
    if hasattr(result,"stages"):
        if not result.stages or any(not isfinite(v) or v<0 for stage in result.stages for v in vars(stage).values()):
            raise ValueError("invalid allocation")
        if not all(isfinite(v) and v>=0 for v in (result.ttft_ms,result.tpot_ms or 0,result.output_tps)):
            raise ValueError("invalid timing")
        return dict(stages=len(result.stages),peak_bytes=result.peak.total,fits=result.fits)
    pipeline = result.metrics.get("pipeline",{})
    count = 0
    for request in result.requests:
        times = request["token_ms"]
        if (
            len(times) != request["output"]
            or not all(map(isfinite,times))
            or times != sorted(times)
            or times[0] < request["arrival_ms"]
        ):
            raise ValueError("token conservation or ordering")
    if "copies" not in pipeline:
        return dict(requests=len(result.requests),segments=0,peak_fraction=0)
    events = pipeline["imports"] + pipeline["copies"]
    for row in result.timeline:
        stages = row["pipeline"]["events"]
        if len(stages)!=result.plan.pp:
            raise ValueError("missing PP stage")
        prev = row["start_ms"]
        for e in stages:
            if e["start_ms"] + 1e-10 < prev:
                raise ValueError("PP dependency")
            prev = e["end_ms"]
        if not isclose(prev, row["end_ms"], abs_tol=1e-10):
            raise ValueError("pipeline completion")
        events.extend(stages)
        events.extend(row.get("draft", {}).get("passes", []))
        if "reshard" in row:
            events.append(row["reshard"])
        for step in row.get("speculation", {}).values():
            if step["rows"] != step["committed"] + step["discarded"]:
                raise ValueError("verification conservation")
    for e in events:
        if not isfinite(e["end_ms"]) or e["end_ms"] < e["start_ms"]:
            raise ValueError("invalid interval")
        service = 0
        for s in e["segments"]:
            count += 1
            if s["end"] < s["start"] or not 0 <= s.get("speed", 1) <= 1 + 1e-9:
                raise ValueError("invalid segment")
            for k, v in s["load"].items():
                if not isfinite(v) or v<0:
                    raise ValueError("invalid resource demand")
                edges[s["start"]][k] += v
                edges[s["end"]][k] -= v
            service += (s["end"] - s["start"]) * s.get("speed", 1)
        if (
            "stage" in e
            and "ms" in e
            and e["segments"]
            and not isclose(service, e["ms"] + e.get("rollback_ms", 0), abs_tol=1e-9)
        ):
            raise ValueError("stage service")
    live = Counter()
    peak = 0
    for t in sorted(edges):
        live.update(edges[t])
        if any(v < -1e-9 or v > 1 + 1e-9 for v in live.values()):
            raise ValueError("resource conservation")
        peak = max(peak, max(live.values(), default=0))
    return {"segments": count, "peak_fraction": peak, "requests": len(result.requests)}


def sensitivity(predict, model, plan, options, axis, values):
    """One-factor sweep using identical seed configurations."""
    rows = []
    for value in values:
        x = predict(model, plan, **dict(options, **{axis: value}))
        rows.append(
            {
                "value": value,
                "output_tps": x.output_tps,
                "ttft_ms": x.ttft_ms,
                "tpot_ms": x.tpot_ms,
                "peak_bytes": x.peak.total if hasattr(x,"stages") else x.peak_bytes,
            }
        )
    return rows
