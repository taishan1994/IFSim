"""Two-pass finite-layout search. Screening never certifies the winner."""

from itertools import product
from ifsim.hardware.device import DEVICES, UnsupportedPrecision
from ifsim.hardware.core import dimensions
from ifsim.distributed.plan import Plan, validate
from ifsim.serving.schedule import Incompatible


def refine(
    model,
    cards,
    *,
    refinement,
    batches=(1, 2, 4, 8, 16, 32, 64),
    max_ttft_ms=None,
    max_tpot_ms=None,
    objective="throughput",
    **options,
):
    from ifsim.planner import predict

    dimensions(cards=cards)
    theory = options.pop("theory", None)
    cfg = dict(refinement)
    log = cfg.pop("log", [])
    limit = cfg.pop("top", None)
    variants = cfg.pop("variants", [{}])
    layouts = cfg.pop("plans", None)
    if cfg or not variants or objective not in ("throughput", "latency", "concurrency"):
        raise ValueError("invalid refinement configuration")
    if limit is not None:
        dimensions(top=limit)
    if layouts is None:
        divisors = [i for i in range(1, cards + 1) if cards % i == 0]
        axes = [
            options.pop(k, default)
            for k, default in [
                ("tp_sizes", divisors),
                ("pp_sizes", divisors),
                ("ep_sizes", [1]),
                ("cp_sizes", [1]),
                ("pcp_sizes", [1]),
                ("dcp_sizes", [1]),
            ]
        ]
        layouts = [
            Plan(t, p, cards // (t * p * e * c * h), e, b, c, h, d)
            for t, p, e, c, h, d, b in product(*axes, batches)
            if cards % (t * p * e * c * h) == 0
        ]

    def score(x, o):
        return (
            -x.output_tps
            if objective == "throughput"
            else -x.plan.requests
            if objective == "concurrency"
            else x.ttft_ms + (o.get("output", 128) - 1) * (x.tpot_ms or 0)
        )

    from .fine_gate import failures as fine_failures

    queue = []
    seen = set()
    start = len(log)
    for plan, v in product(layouts, variants):
        p = Plan(**plan) if isinstance(plan, dict) else plan
        o = dict(options, **v)
        if any(
            o.get(k) is not None
            for k in (
                "requests",
                "traffic",
                "pd",
                "agent",
                "prefix_cache",
                "experiment",
            )
        ):
            raise ValueError("refinement requires static core prediction")
        key = p, repr(sorted(o.items()))
        if key in seen:
            continue
        seen.add(key)
        row = dict(plan=vars(p).copy(), variant=repr(v))
        log.append(row)
        try:
            if p.cards != cards:
                raise Incompatible("inventory")
            validate(model, p)
            if p.ep > 1 and not model.experts:
                raise Incompatible("dense EP")
            device = o.get("device", DEVICES["h100"])
            bound = o.get("reserve", 2) * 2**30
            row["minimum_bytes"] = bound
            if bound > device.gib * 2**30:
                raise Incompatible("reserve exceeds capacity")
            row.update(status="pending")
            try:
                x = predict(model, p, **dict(o, exact_decode=False))
                row.update(fast_tps=x.output_tps, midpoint_fits=x.fits)
                priority = float("inf") if fine_failures(x) else score(x, o)
            except (Incompatible, UnsupportedPrecision) as exc:
                row.update(estimate_failed=str(exc))
                priority = float("inf")
            queue.append((priority,p,o,row))
        except (Incompatible, UnsupportedPrecision) as e:
            row.update(status="pruned", reason=str(e))
    winners = []
    for _, p, o, row in sorted(queue, key=lambda q: q[0])[:limit]:
        try:
            x = predict(model, p, **dict(o, exact_decode=True))
        except (Incompatible, UnsupportedPrecision) as e:
            row.update(status="rejected", reason=str(e))
            continue
        fine_errors = fine_failures(x)
        reason = (
            "memory"
            if not x.fits
            else fine_errors[0]
            if fine_errors
            else "ttft"
            if max_ttft_ms is not None and x.ttft_ms > max_ttft_ms
            else "tpot"
            if max_tpot_ms is not None and (x.tpot_ms or 0) > max_tpot_ms
            else "token_slo"
            if not x.extensions.get("tokens", {}).get("met", True)
            else None
        )
        row.update(
            status="rejected" if reason else "verified",
            reason=reason,
            exact_tps=x.output_tps,
            positions=len(x.decode_intervals),
            error_tps=x.output_tps-row["fast_tps"] if "fast_tps" in row else None,
        )
        if not reason:
            if theory is not None:
                from .studies import attach

                attach(x, model, dict(o, exact_decode=True), theory)
            winners.append((score(x, o), x, row))
    pending = sum(r["status"] == "pending" for r in log[start:])
    for _, x, row in winners:
        x.extensions["refinement"] = dict(
            exhaustive=not pending,
            pending=pending,
            screened=len(log) - start,
            reviewed=len(queue) - pending,
            variant=row["variant"],
        )
    return [x for _, x, _ in sorted(winners, key=lambda a: a[0])]
