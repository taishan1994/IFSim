"""Finite-grid sustainable arrival rates or fixed-concurrency admission."""

from dataclasses import replace
from math import isfinite
from itertools import product
from ifsim.hardware.core import dimensions
from ifsim.hardware.device import UnsupportedPrecision
from ifsim.distributed.plan import Plan
from ifsim.serving.continuous import Request, distribution
from ifsim.serving.traffic import TrafficConfig
from ifsim.serving.schedule import Incompatible
from ifsim.serving.activity import activity, states


def integrate(states, watts, hourly):
    if any(
        not isfinite(v) or v < 0 for v in (*states.values(), *watts.values(), hourly)
    ):
        raise ValueError("invalid power, time or hourly price")
    return dict(
        card_ms=states,
        joules=sum(watts[k] * v for k, v in states.items()) / 1000,
        cost=sum(states.values()) * hourly / 3600000,
    )


def capacity(
    model,
    cards,
    *,
    capacity,
    batches=(1, 2, 4, 8, 16, 32, 64),
    traffic=None,
    max_ttft_ms=None,
    max_tpot_ms=None,
    objective="capacity",
    **options,
):
    from ifsim.planner import predict

    theory = options.pop("theory", None)
    cfg = dict(capacity)
    watts = cfg.pop("watts", None)
    hourly = cfg.pop("hourly", None)
    risk = cfg.pop("risk", 0)
    log = cfg.pop("log", [])
    plans = cfg.pop("plans", [Plan(tp=cards)])
    hold = tuple(cfg.pop("holdout", ()))
    inventory = cfg.pop("inventory", True)
    multiple = cfg.pop("multiple", 10)
    variants = cfg.pop("variants", [{}])
    energy_budget = cfg.pop("joules_per_good", None)
    cost_budget = cfg.pop("cost_per_good", None)
    pareto = cfg.pop("pareto", False)
    pareto_metrics = tuple(cfg.pop("pareto_metrics", ("good_qps", "cost_per_good")))
    dimensions(cards=cards, multiple=multiple)
    if isinstance(traffic, dict):
        traffic = TrafficConfig(**traffic)
    rates = cfg.pop("qps", [traffic.qps]) if traffic else [None]
    if (
        cfg
        or not 0 <= risk <= 1
        or objective not in ("capacity", "cost", "energy", "goodput")
        or hold
        and (not traffic or set(hold) & set(traffic.seeds))
        or not watts
        and (energy_budget is not None or objective == "energy")
    ):
        raise ValueError("invalid capacity axes, energy assumption or holdout")
    if any(
        options.get(k) is not None for k in ("pd", "agent", "prefix_cache", "requests")
    ):
        raise ValueError("capacity requires fixed concurrency or standalone traffic")
    rows = []
    from .fine_gate import failures as fine_failures

    for plan, b, qps, v in product(plans, batches, rates, variants):
        p = replace(Plan(**plan) if isinstance(plan, dict) else plan, batch=b)
        opts = {**options, **v}
        info = dict(batch=b, qps=qps, plan=vars(p).copy(), variant=repr(v))
        log.append(info)
        spec = (opts.get("experiment") or {}).get("speculation") or {}
        from ..model.draft import pool_cards

        extra = pool_cards(spec["draft_pool"]) if "draft_pool" in spec else 0
        if p.cards * (traffic.max_replicas if traffic else 1) + extra > cards:
            info.update(reason="inventory")
            continue
        runs = []
        try:
            if traffic:
                for seeds in (traffic.seeds, hold):
                    if not seeds:
                        continue
                    t = replace(traffic, qps=qps, seeds=seeds)
                    r = predict(
                        model,
                        p,
                        traffic=t,
                        target_ttft_ms=max_ttft_ms,
                        target_tpot_ms=max_tpot_ms,
                        **opts,
                    )
                    if fine_failures(r):
                        raise Incompatible("/".join(fine_failures(r)))
                    if seeds == traffic.seeds:
                        x = r
                    for a in r.metrics["runs"]:
                        total = cards * a["end_ms"] if inventory else a["card_ms"]
                        busy = a["busy_card_ms"]
                        loading = a["loading_card_ms"]
                        runs.append(
                            dict(
                                seed=a["seed"],
                                holdout=seeds == hold,
                                good=a["good"],
                                rate=a["good_qps"],
                                risk=1 - a["success_rate"],
                                stable=a["sustainable"],
                                states=states(total, busy, loading),
                                **(
                                    {"busy_by_role": a["busy_by_role"]}
                                    if "busy_by_role" in a
                                    else {}
                                ),
                            )
                        )
            else:
                count = multiple * p.requests
                prompt, out = opts.get("prompt", 512), opts.get("output", 128)
                trace = [Request(str(i), prompt, out) for i in range(count)]
                x = predict(model, p, requests=trace, closed_loop=True, **opts)
                good = sum(
                    (max_ttft_ms is None or a["ttft_ms"] <= max_ttft_ms)
                    and (max_tpot_ms is None or (a["tpot_ms"] or 0) <= max_tpot_ms)
                    for a in x.requests
                )
                total = (cards if inventory else p.cards + extra) * x.elapsed_ms
                by_role = activity(x, p, (spec.get("draft_pool") or {}).get("tp", 1))
                busy = sum(by_role.values())
                runs.append(
                    dict(
                        good=good,
                        rate=1000 * good / x.elapsed_ms,
                        risk=1 - good / count,
                        stable=x.fits,
                        busy_by_role=by_role,
                        states=states(total, busy),
                    )
                )
                info.update(
                    input_tps=1000 * prompt * count / x.elapsed_ms,
                    output_tps=x.output_tps,
                    max_itl_ms=(x.metrics.get("itl_ms") or {}).get("max"),
                    ttft=distribution(a["ttft_ms"] for a in x.requests),
                    tpot=distribution(a["tpot_ms"] for a in x.requests),
                )
        except (Incompatible, UnsupportedPrecision) as e:
            info.update(reason=str(e))
            continue
        price = hourly if hourly is not None else traffic.gpu_hourly if traffic else 0
        for a in runs:
            bill = integrate(
                a.pop("states"), watts or dict(idle=0, busy=0, loading=0), price
            )
            if not watts:
                bill["joules"] = None
            a.update(bill)
        info.update(
            runs=runs, concurrency=p.requests, good_qps=min(a["rate"] for a in runs)
        )
        from .fine_audit import attach as attach_fine_audit

        attach_fine_audit(info, x)
        if hasattr(x, "pricing"):
            info["evidence_contract"] = x.pricing.get("evidence_contract", {})
            info["event_replay"] = x.pricing.get("fine_event_replay", {})
            info["fine_robust"] = x.pricing.get("fine_robust", {})
        from .fine_gate import failures as fine_failures

        robust_failures = fine_failures(x)
        if robust_failures:
            info.update(reason="/".join(robust_failures))
            continue
        if any(
            not a["stable"] or not a["good"] or a["risk"] > risk + 1e-12 for a in runs
        ):
            info.update(reason="slo_or_stability")
            continue
        cost = max(a["cost"] / a["good"] for a in runs)
        energy = max(a["joules"] / a["good"] for a in runs) if watts else None
        info.update(cost_per_good=cost, joules_per_good=energy)
        if (energy_budget is not None and energy > energy_budget) or (
            cost_budget is not None and cost > cost_budget
        ):
            info.update(reason="budget")
            continue
        info.update(reason="accepted")
        x.metrics["capacity"] = info
        if theory is not None:
            from .studies import attach

            actual = (
                dict(opts, traffic=x.traffic)
                if traffic
                else dict(opts, requests=trace, closed_loop=True)
            )
            attach(x, model, actual, theory)
        score = dict(
            cost=cost,
            energy=energy,
            capacity=-(qps or p.requests),
            goodput=-info["good_qps"],
        )[objective]
        rows.append(((score, cost, -info["good_qps"]), x))
    ordered = [x for _, x in sorted(rows, key=lambda a: a[0])]
    if not pareto:
        return ordered
    allowed = {"good_qps", "cost_per_good", "joules_per_good", "capacity"}
    if not pareto_metrics or any(x not in allowed for x in pareto_metrics):
        raise ValueError("invalid capacity pareto_metrics")

    def value(row, metric):
        info = row.metrics["capacity"]
        if metric == "capacity":
            return info["good_qps"]
        return info[metric]

    maximize = {"good_qps", "capacity"}

    def dominates(left, right):
        return (
            all(
                value(left, metric) >= value(right, metric)
                if metric in maximize
                else value(left, metric) <= value(right, metric)
                for metric in pareto_metrics
            )
            and any(
                value(left, metric) > value(right, metric)
                if metric in maximize
                else value(left, metric) < value(right, metric)
                for metric in pareto_metrics
            )
        )

    frontier = [
        row
        for row in ordered
        if not any(dominates(other, row) for other in ordered if other is not row)
    ]
    for row in frontier:
        row.metrics["capacity"]["pareto"] = True
        row.metrics["capacity"]["pareto_metrics"] = pareto_metrics
    return frontier
