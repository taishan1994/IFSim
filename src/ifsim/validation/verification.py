"""Independent invariants and paired finite differences for theory reports."""

from collections import Counter
from dataclasses import replace
from itertools import product, combinations
from math import isclose, isfinite
from . import review


def verify(reports):
    checks = {}

    def check(label, ok):
        checks[label] = "checked" if ok else "failed"

    def same(a, b):
        return isclose(a, b, abs_tol=1e-8, rel_tol=1e-9)

    for name in ("events", "mesh"):
        if name not in reports:
            checks[name] = "skipped"
            continue
        g = reports[name]
        times = g["events"]
        check(
            name + ".path",
            same(
                g["ms"],
                sum(
                    times[k]["end_ms"] - times[k]["start_ms"]
                    for k in g["critical_path"]
                ),
            ),
        )
        service = Counter()
        edges = True
        tails = {}
        for n in g["nodes"]:
            event = times[n["id"]]
            start = event["start_ms"]
            parents = list(n.get("deps", ()))
            stream = n.get("stream")
            if stream is not None:
                if stream in tails:
                    parents.append(tails[stream])
                tails[stream] = n["id"]
            edges &= start + 1e-9 >= n.get("release", 0) and all(
                k in times and times[k]["end_ms"] <= start + 1e-9 for k in parents
            )
            edges &= (
                event["end_ms"] - start + 1e-9 >= n["ms"]
                and event["end_ms"] <= g["ms"] + 1e-9
            )
            for k, v in n.get("load", {}).items():
                service[k] += n["ms"] * v
        check(name + ".dependencies", edges)
        integrated = Counter()
        ok = True
        t = 0.0
        for span in g["segments"]:
            ok &= same(span["start"], t) and span["end"] >= t
            for k, v in span["load"].items():
                ok &= 0 <= v <= 1 + 1e-9
                integrated[k] += (span["end"] - t) * v
            t = span["end"]
        check(
            name + ".capacity",
            ok
            and same(t, g["ms"])
            and all(
                same(integrated[k], service[k]) for k in set(integrated) | set(service)
            ),
        )
        check(
            name + ".service",
            all(
                same(service[k], g["resource_ms"].get(k, 0))
                and service[k] <= g["ms"] + 1e-9
                for k in set(service) | set(g["resource_ms"])
            ),
        )
    if "mesh" in reports:
        g = reports["mesh"]
        flows = g["transfers"]
        check("unique_transfers", len({f["id"] for f in flows}) == len(flows))
        wire = Counter()
        for f in flows:
            for edge in f["route"]:
                wire[edge] += f["bytes"]
        check(
            "link_bytes",
            all(
                same(wire[k], v)
                and v / g["link_gbs"][k] / 1e6 <= g["resource_ms"][k] + 1e-9
                for k, v in g["wire_bytes"].items()
            )
            and wire.keys() == g["wire_bytes"].keys(),
        )
    if "arena" in reports:
        for a in reports["arena"]["gpus"]:
            t = a["trace"]
            check(
                f"release/{a['gpu']}",
                a["oom"] is None and (not t or t[-1]["used"] == a["base"]),
            )
    if "tensors" in reports:
        check(
            "weights",
            all(
                x["weights"] == x["payload"] + x["scales"] + x["zeros"]
                for x in reports["tensors"]["operators"]
                if "payload" in x
            ),
        )
    if "fusion" in reports:
        f = reports["fusion"]
        check(
            "fusion",
            sum(
                x["read_bytes"] + x["write_bytes"]
                for x in reports["tensors"]["kernels"]
            )
            == sum(x["bytes"] + x["saved"] for x in f["groups"]),
        )
    if "stream" in reports:
        check(
            "requests",
            all(
                a["arrivals"] == a["completed"] + a["cancelled"]
                for a in reports["stream"]["runs"]
            ),
        )
    return checks


def verification(result, model, options, reports, *, baseline=None, strict=False):
    checks = verify(reports)
    primary = review(result)
    checks.update(primary["checks"])
    from ifsim.planner.integration import current

    if (
        current()
        or (getattr(result, "execution", None) or {}).get("integrated")
        or getattr(result, "metrics", {}).get("integrated")
    ):
        from .billing import reconcile

        try:
            checks.update(reconcile(result, options))
        except (
            TypeError,
            KeyError,
            ValueError,
            IndexError,
            ZeroDivisionError,
            AttributeError,
        ):
            checks["integrated.structure"] = "failed"
    metrics = {}
    for key in ("ttft_ms", "tpot_ms", "output_tps", "peak_bytes"):
        value = getattr(result, key, None)
        if key == "peak_bytes" and hasattr(result, "stages"):
            value = result.peak.total
        if value is not None:
            metrics[key] = value
    if hasattr(result, "stages"):
        steps = options.get("output", 128) - 1
        if not result.extensions.keys() & {"pipeline", "speculation", "output_path"}:
            check_rate = (
                1000
                * result.plan.requests
                * (steps + 1)
                / (result.ttft_ms + steps * (result.tpot_ms or 0))
            )
            checks["denominator"] = (
                "checked" if isclose(result.output_tps, check_rate) else "failed"
            )
    elif hasattr(result, "traffic") and "runs" in result.metrics:
        runs = result.metrics["runs"]
        if all("counts" in a and "arrivals" in a for a in runs):
            checks["arrival_balance"] = (
                "checked"
                if all(sum(a["counts"].values()) == a["arrivals"] for a in runs)
                else "failed"
            )
    delta = {k: metrics[k] - v for k, v in (baseline or {}).items()}
    failed = [k for k, v in checks.items() if v == "failed"]
    if strict and failed:
        raise ValueError("failed invariants: " + str(failed))
    return dict(
        checks=checks,
        failed=failed,
        metrics=metrics,
        delta=delta,
        evidence=dict(logical="A", roofline="B", schedule="C", random="D"),
    )


def interactions(
    result, model, options, reports, *, axes, metric="output_tps", base=None
):
    from ifsim.planner import predict
    from ifsim.serving.schedule import Incompatible

    if len(axes) < 2 or any(len(v) < 2 for v in axes.values()):
        raise ValueError("need at least two axes with two levels")
    names = list(axes)
    data = {}
    points = []
    for idx in product(*(range(len(v)) for v in axes.values())):
        config = dict(options if base is None else base)
        changes = {k: axes[k][i] for k, i in zip(names, idx)}
        p = replace(
            result.plan, **{k: v for k, v in changes.items() if k in vars(result.plan)}
        )
        config.update({k: v for k, v in changes.items() if k not in vars(result.plan)})
        try:
            x = predict(model, p, **config)
            v = (
                x.peak.total
                if metric == "peak_bytes" and hasattr(x, "stages")
                else getattr(x, metric, None)
            )
            if v is None:
                v = getattr(x, "metrics", {}).get(metric)
            if not isinstance(v, (float, int)) or not isfinite(v):
                raise ValueError("metric must be a finite scalar")
            data[idx] = v if x.fits else None
        except Incompatible:
            data[idx] = None
        points.append(dict(index=idx, value=data[idx]))
    pairs = []
    for i, j in combinations(range(len(names)), 2):
        values = [
            data[tuple(int(k in subset) for k in range(len(names)))]
            for subset in [(), (i,), (j,), (i, j)]
        ]
        a, b, c, d = values
        pairs.append(
            dict(
                axes=[names[i], names[j]],
                interaction=None if None in values else d - b - c + a,
            )
        )
    return dict(metric=metric, axes=names, points=points, pairs=pairs)
