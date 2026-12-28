"""Robust search using explicit scenario envelopes, not confidence intervals."""

from ifsim.hardware.core import positive


def _fine(row):
    return (getattr(row, "pricing", {}) or {}).get("fine_search", {}) or {}


def _fine_allowed(row):
    from .fine_gate import failures

    return not failures(row)


def point(row, options, watts, hourly):
    fine = _fine(row)
    if hasattr(row, "traffic"):
        m = row.metrics
        scope = m["search_metrics"]
        consumed = sum(x["card_ms"] for x in m["runs"])
        completed = sum(
            x.get("met", False) for x in getattr(row, "tasks", row.requests)
        )
        volume = scope["good_qps"]
        latency = scope["latency_ms"]["p99"]
        if fine.get("enabled") and fine.get("latency_ms") is not None:
            latency = fine["latency_ms"]
        cost = scope["cost_per_good_request"]
        if fine.get("cost_per_good_request") is not None:
            cost = fine["cost_per_good_request"]
    elif hasattr(row,"timeline") and "latency_ms" in row.metrics:
        m=row.metrics
        runs=m.get("monte_carlo",{}).get("runs",[])
        duration=sum(s["elapsed_ms"] for s in runs) if runs else row.elapsed_ms
        completed=sum(s["request_count"] for s in runs) if runs else len(row.requests)
        volume=1000*completed/duration
        latency=m["latency_ms"]["p99"]
        consumed=duration*m.get("speculation",{}).get("total_cards",row.plan.cards)
        cost=consumed*hourly/(3600000*completed) if hourly is not None else None
    elif hasattr(row, "extensions"):
        completed = row.plan.requests
        latency = row.ttft_ms + (options.get("output", 128) - 1) * (row.tpot_ms or 0)
        if fine.get("enabled") and fine.get("latency_ms") is not None:
            latency = fine["latency_ms"]
        volume = 1000 * completed / latency
        consumed = row.plan.cards * latency
        cost = consumed * hourly / (3600000 * completed) if hourly is not None else None
    else:
        raise ValueError("frontier requires static or open traffic search")
    data = {"rps": volume, "latency_ms": latency, "card_ms": consumed / completed}
    if watts is not None:
        data["joules"] = watts * data["card_ms"] / 1000
    if cost is not None:
        data["cost"] = cost
    return data


def identity(x):
    return (
        x.plan,
        repr(getattr(x, "pd", None)),
        repr(getattr(x, "traffic", None)),
        getattr(x, "prefill_chunk_size", None),
        repr(getattr(x, "metrics", {}).get("cache")),
        getattr(x, "metrics", {}).get("prefill_chunk_size"),
    )


def frontier(search, args, options, cases=None, watts=None, hourly=None, only=True):
    from ifsim.planner.assumptions import bounds

    power = bounds(watts) if watts is not None else None
    watts = power[1] if power else None
    if hourly is not None:
        positive(hourly=hourly)
        if options.get("traffic") is not None:
            raise ValueError("traffic uses its own hourly price")
    base = [row for row in search(*args, **options) if _fine_allowed(row)]
    if not base:
        return []
    profiles = {"base": {}}
    if cases:
        if "base" in cases:
            raise ValueError("base is reserved")
        profiles.update(cases)
    tables = {}
    for name, changes in profiles.items():
        if not isinstance(changes, dict) or set(changes) - {
            "device",
            "scenario",
            "performance_model",
            "execution_profile",
            "topology",
            "prompt",
            "output",
            "experiment",
        }:
            raise ValueError("unsupported scenario variable")
        opts = {**options, **changes}
        if isinstance(opts.get("device"), str):
            from ifsim.hardware.device import DEVICES

            opts["device"] = DEVICES[opts["device"]]
        if isinstance(opts.get("topology"), dict):
            from ifsim.distributed.topology import Topology

            opts["topology"] = Topology(**opts["topology"])
        rows = base if name == "base" else [
            row for row in search(*args, **opts) if _fine_allowed(row)
        ]
        table = {}
        for row in rows:
            key = identity(row)
            if key in table:
                raise ValueError(
                    "ambiguous candidate identity; fix secondary search axes"
                )
            table[key] = point(row, opts, watts, hourly)
        tables[name] = table
    keys = set.intersection(*(set(t) for t in tables.values()))
    reports = {}
    for key in keys:
        samples = {name: t[key] for name, t in tables.items()}
        ranges = {
            k: [
                min(x[k] for x in samples.values()),
                max(x[k] for x in samples.values()),
            ]
            for k in samples["base"]
        }
        if power:
            ranges["joules"][0] = ranges["card_ms"][0] * power[0] / 1000
        changes = {
            name: {k: v - samples["base"][k] for k, v in data.items()}
            for name, data in samples.items()
        }
        reports[key] = {
            "samples": samples,
            "ranges": ranges,
            "delta": changes,
            "watts": power,
            "joules_per_watt": [v / 1000 for v in ranges["card_ms"]],
        }

    def vector(k):
        return [
            -v[0] if name == "rps" else v[1] for name, v in reports[k]["ranges"].items()
        ]

    def dominates(a, b):
        pairs = list(zip(vector(a), vector(b)))
        return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)

    output = []
    for row in base:
        key = identity(row)
        if key not in keys:
            continue
        report = reports[key]
        pricing = getattr(row, "pricing", {}) or {}
        report["evidence_contract"] = pricing.get("evidence_contract", {})
        report["fine_event_replay"] = pricing.get("fine_event_replay", {})
        report["fine_robust"] = pricing.get("fine_robust", {})
        report["fine_multi_search"] = pricing.get("fine_multi_search", {})
        report["pareto"] = not any(dominates(x, key) for x in keys)
        report["rank_reversals"] = [
            name
            for name, t in tables.items()
            if any(
                (tables["base"][key]["rps"] - tables["base"][x]["rps"])
                * (t[key]["rps"] - t[x]["rps"])
                < 0
                for x in keys
            )
        ]
        if report["pareto"] or not only:
            dst = row.extensions if hasattr(row, "extensions") else row.metrics
            dst["frontier"] = report
            output.append(row)
    return output
