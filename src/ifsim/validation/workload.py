"""Keep service rates separate from the amount of work actually served."""

from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class Workload:
    zero_drop: bool = False
    require_routes: bool = False
    no_truncation: bool = False
    no_downgrade: bool = False
    no_reroute: bool = False
    required_checks: tuple = ()
    downgraded_variants: tuple = ()

    def __post_init__(self):
        for key, value in vars(self).items():
            if key not in ("required_checks", "downgraded_variants") and type(value) is not bool:
                raise ValueError(f"{key} must be boolean")
        for names in (self.required_checks, self.downgraded_variants):
            if not isinstance(names, (list, tuple)) or not all(isinstance(v, str) and v for v in names):
                raise ValueError("expected a sequence of check or variant names")


def intervals(req):
    samples = []
    partial = False
    count = 0
    for r in req:
        times = r.get("token_ms", ())
        if len(times) > 1:
            samples.extend(b - a for a, b in pairwise(times))
            count += len(times) - 1
        elif not times and r.get("max_gap_ms") is not None and (
                r.get("output", 2) > 1 and (r.get("tpot_ms") is not None or r["max_gap_ms"])):
            samples.append(r["max_gap_ms"])
            partial = True
    return dict(itl_ms=max(samples, default=None), itl_samples=count if not partial else None,
                itl_status="max_only" if partial else "observed" if samples else "no_samples",
                tpot_samples=sum(r.get("tpot_ms") is not None for r in req))


def truncated_tokens(r):
    """A conversation can drop both input history and a cancelled output tail."""
    reported=r.get("truncated_tokens",0)
    missing=max(0,r.get("output",0)-len(r["token_ms"])) if "token_ms" in r else 0
    if "raw_prompt_tokens" in r:
        return reported+max(missing,r.get("output_truncated_tokens",0))
    return max(reported,missing)


def qualify(x, opts, results, config, variant):
    ext = getattr(x, "extensions", None) or getattr(x, "metrics", {})
    expert = ext.get("experts") or ext.get("routing") or {}
    assignments, accepted = expert.get("assignments", 0), expert.get("accepted", 0)
    dropped = expert.get("dropped", 0)
    missing = max(0, assignments - accepted)
    rerouted = expert.get("rerouted", 0)
    checks = {}
    if config.required_checks:
        from .billing import reconcile
        checks.update(reconcile(x, opts))
        checks.update(ext.get("theory", {}).get("verification", {}).get("checks", {}))
        checks.update(ext.get("contract", {}).get("checks", {}))
    for row in results:
        requests = [r for r in getattr(x, "requests", ext.get("client", {}).get("requests", ()))
                    if "seed" not in row or r.get("seed", row["seed"]) == row["seed"]]
        truncated = sum(truncated_tokens(r) for r in requests)
        cancelled = any(r.get("cancelled") for r in requests)
        if cancelled:
            row["failures"].append("cancelled")
        rejected = sum(r.get("status", "completed") != "completed" or bool(r.get("cancelled")) for r in requests)
        downgraded = sum(bool(r.get("downgraded") or r.get("fallback")) for r in requests)
        if variant in config.downgraded_variants:
            downgraded = max(downgraded, len(requests) or 1)
        skipped = [k for k in config.required_checks if checks.get(k) != "checked"]
        row["workload"] = dict(
            assignments=assignments, accepted=accepted, missing_routes=missing,
            dropped=dropped, rerouted=rerouted, truncated_tokens=truncated,
            unserved=rejected, downgraded=downgraded, missing_checks=skipped,
            same_volume=not (missing or rejected or truncated or dropped or downgraded),
            changed_routing=bool(rerouted or missing))
        for name, failed in (
            ("zero_drop", config.zero_drop and (dropped or rejected)),
            ("require_routes", config.require_routes and
             (missing or accepted != assignments or bool((opts.get("experiment") or {}).get("experts")) and not expert
              or bool(getattr(x, "pricing", {}).get("effective", {}).get("routing")) and not expert)),
            ("no_truncation", config.no_truncation and truncated),
            ("no_downgrade", config.no_downgrade and downgraded),
            ("no_reroute", config.no_reroute and rerouted),
        ):
            if failed:
                row["failures"].append(name)
        row["failures"].extend("unchecked:" + k for k in skipped)
