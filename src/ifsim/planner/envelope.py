"""One-axis finite scenarios and observable brackets of changes in ranking."""

from dataclasses import replace
from math import isfinite
from itertools import combinations

AXES = ("sfu_gops", "bandwidth", "acceptance", "hit_rate", "arrival_scale")


def scenarios(cfg):
    if cfg is None:
        return {}
    if not isinstance(cfg, dict) or not cfg or set(cfg) - set(AXES):
        raise ValueError("unknown sensitivity parameter")
    points = {}
    for k, values in cfg.items():
        if not isinstance(values, (list, tuple)) or len(set(values)) < 2:
            raise ValueError("provide at least two distinct sensitivity values")
        for v in sorted(set(values)):
            if (
                type(v) not in (int, float)
                or not isfinite(v)
                or not (0 <= v <= 1 if k in ("acceptance", "hit_rate") else v > 0)
            ):
                raise ValueError("invalid sensitivity value for " + k)
            points[f"{k}={v}"] = k, v
    return points


def vary(opts, axis, value):
    from .certificate import settings
    from .integration import parse
    from ifsim.hardware.device import DEVICES
    from ifsim.hardware.execution import resolve_execution
    from ifsim.serving.prefix_cache import PrefixCacheConfig

    out = dict(opts)
    if axis == "sfu_gops":
        if parse(opts.get("integrated")) is None:
            raise ValueError("SFU sweep requires integrated operators")
        out = settings(opts, {}, dict(integrated=dict(operators=dict(sfu_gops=value))))
    elif axis == "bandwidth":
        device = opts.get("device", DEVICES["h100"])
        if opts.get("performance_model", "ideal") != "ideal":
            out["execution_profile"], _ = resolve_execution(
                device,
                opts["performance_model"],
                opts.get("execution_profile"),
                opts.get("scenario"),
            )
        out["device"] = replace(device, bandwidth=value)
    elif axis == "acceptance":
        exp = dict(opts.get("experiment") or {})
        spec = exp.get("speculation")
        if spec:
            if any(k in spec for k in ("accepted", "nodes", "request_paths")):
                raise ValueError("sweep expects a scalar acceptance model")
            out["experiment"] = dict(exp, speculation=dict(spec, acceptance=value))
    elif axis == "hit_rate":
        prompt = opts.get("prompt", 512)
        n = min(int(value * prompt), prompt - opts.get("logits_to_keep", 1))
        cache = opts.get("prefix_cache")
        if cache is not None:
            if opts.get("requests") and any(
                (r.get("token_ids") if isinstance(r, dict) else r.token_ids) is not None
                for r in opts["requests"]
            ):
                raise ValueError(
                    "synthetic hit sweep conflicts with explicit prefix identities"
                )
            if isinstance(cache, dict):
                cache = PrefixCacheConfig(**cache)
            out["prefix_cache"] = replace(cache, shared_tokens=n)
        elif opts.get("traffic"):
            policy = parse(opts.get("integrated"))
            if not policy or not policy.prefix:
                raise ValueError("open hit sweep requires a prefix pool")
            out = settings(
                opts, {}, dict(integrated=dict(prefix=dict(reuse_fraction=value)))
            )
        else:
            if not n:
                out.pop("kv_source", None)
            out["cached_tokens"] = n
    else:
        if not opts.get("traffic"):
            raise ValueError("arrival scale requires open traffic")
        out["traffic"] = replace(opts["traffic"], qps=opts["traffic"].qps * value)
    return out


def report(records, points, metric, minimize):
    if not points:
        return
    visible = [r for r in records if r["status"] not in ("pruned", "pending")]
    for i, r in enumerate(visible):
        r["sensitivity"] = dict(
            id=i, objective=metric, axes={}, flips=[], grid_only=True
        )
        report = r["sensitivity"]
        for case, (axis, value) in points.items():
            sample = r["cases"][case]
            scores = [v.get(metric) for v in sample]
            if metric in ("concurrency", "qps"):
                scores = [r.get("worst", {}).get(metric)]
            score = None if None in scores else (max if minimize else min)(scores)
            valid = score is not None and not any(v["failures"] for v in sample)
            curve = report["axes"].setdefault(axis, dict(points=[]))
            actual = [
                s["effective_hit_rate"]
                for s in sample
                if s.get("effective_hit_rate") is not None
            ]
            curve["points"].append(
                dict(
                    value=value,
                    score=score,
                    feasible=valid,
                    **(
                        dict(realized_hit_range=[min(actual), max(actual)])
                        if actual
                        else {}
                    ),
                )
            )
        for curve in report["axes"].values():
            values = [p["score"] for p in curve["points"] if p["feasible"]]
            curve["range"] = [min(values), max(values)] if values else None
            curve["complete"] = len(values) == len(curve["points"])
    for a, b in combinations(visible, 2):
        left, right = a["sensitivity"], b["sensitivity"]
        for axis, data in left["axes"].items():
            before = None
            for x, y in zip(data["points"], right["axes"][axis]["points"]):
                if not x["feasible"] or not y["feasible"]:
                    before = None
                    continue
                diff = (x["score"] - y["score"]) * (-1 if minimize else 1)
                if not diff:
                    continue
                if before and diff * before[1] < 0:
                    for mine, other, direction in ((left, right, 1), (right, left, -1)):
                        mine["flips"].append(
                            dict(
                                axis=axis,
                                against=other["id"],
                                other_variant=(a if other is left else b)["variant"],
                                bracket=[before[0], x["value"]],
                                wins_above=direction * diff > 0,
                            )
                        )
                before = x["value"], diff
