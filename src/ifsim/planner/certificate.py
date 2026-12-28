"""Exhaustive finite-grid certification over paired workloads and pricing assumptions."""

from dataclasses import replace
from itertools import product
from math import isfinite
from ifsim.distributed.plan import Plan, validate
from ifsim.hardware.core import dimensions, positive
from ifsim.hardware.device import DEVICES, UnsupportedPrecision
from ifsim.serving.continuous import Request, distribution
from ifsim.serving.schedule import Incompatible
from ifsim.serving.traffic import TrafficConfig
from .integration import current, parse

OBJECTIVES = {
    "throughput": "output_tps",
    "goodput": "good_qps",
    "good_token_throughput": "good_token_tps",
    "latency": "latency_p99_ms",
    "concurrency": "concurrency",
    "sustainable_qps": "qps",
    "cost": "cost_per_good",
    "energy": "joules_per_good",
    "energy_per_token": "joules_per_token",
    "cost_per_token": "cost_per_token",
}
MINIMIZE = {
    "cost_per_token",
    "joules_per_good",
    "joules_per_token",
    "latency_p99_ms",
    "cost_per_good",
    "ttft_ms",
    "tpot_ms",
    "peak_bytes",
}


def merge(left, right):
    result = dict(left)
    for k, v in right.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = merge(result[k], v)
        else:
            result[k] = v
    return result


def settings(base, variant, case):
    result = base.copy()
    for patch in (variant, case):
        if (
            "integrated" in patch
            and isinstance(patch["integrated"], dict)
            and "auto" not in patch["integrated"]
        ):
            prev = parse(result.get("integrated"))
            if prev is not None:
                prev = {
                    k: False if v is None and k in prev._explicit_off else v
                    for k, v in prev.describe().items()
                }
                patch = dict(patch, integrated=merge(prev, patch["integrated"]))
        if isinstance(patch.get("pd"), dict) and result.get("pd") is not None:
            prev = result["pd"]
            patch = dict(
                patch,
                pd=replace(prev, **patch["pd"])
                if not isinstance(prev, dict)
                else {**prev, **patch["pd"]},
            )
        result.update(patch)
    if isinstance(result.get("device"), str):
        result["device"] = DEVICES[result["device"]]
    if isinstance(result.get("topology"), dict):
        from ifsim.distributed.topology import Topology

        result["topology"] = Topology(**result["topology"])
    return result


def constrain_targets(opts, limits):
    """Enforce the user's caps *after* merging the candidate and scenario.

    The service counts violations in the original arrival cohort. A stricter
    local target is legal. None only removes the local preference.
    """
    resolved = {}
    for key in ("ttft_ms", "tpot_ms"):
        name = "target_" + key
        preference = opts.get(name)
        cap = limits.get("max_" + key)
        if preference is not None:
            positive(**{name: preference})
        if cap is not None:
            opts[name] = cap if preference is None else min(preference, cap)
        resolved[key] = opts.get(name)
    return resolved


def summaries(x, o, cards, price, limits):
    """Return one score per seed. The feasible set uses every observed seed."""
    if not x.fits:
        raise Incompatible("memory")
    if hasattr(x, "pd"):
        from .pool_certificate import scores

        yield from scores(x, cards, price, limits)
        return
    if getattr(x, "traffic", None):
        cfg = x.traffic
        for run in x.metrics["runs"]:
            seed = run["seed"]
            req = [
                r
                for r in x.requests
                if r["seed"] == seed
                and cfg.warmup_ms <= r["arrival_ms"] < cfg.horizon
                and r["status"] == "completed"
            ]
            failures = run["violations"].copy()
            if not req:
                yield dict(
                    seed=seed,
                    arrivals=run["arrivals"],
                    failures=failures or ["no completions"],
                )
                continue
            peak = run.get("peak_bytes", x.metrics["peak_bytes"])
            rows = sample(
                req,
                run["end_ms"],
                cards,
                price,
                run["good"],
                run["good_qps"],
                run["input_tps"],
                run["output_tps"],
                peak,
                limits,
                failures,
                check_max=False,
            )
            rows.update(
                seed=seed,
                arrivals=run["arrivals"],
                success=run["success_rate"],
                hit_rate=run.get("hit_rate", 0),
            )
            if rows["hit_rate"] < limits.get("min_hit_rate", 0):
                failures.append("min_hit_rate")
            yield rows
        return
    failures = []
    if hasattr(x, "stages"):
        output = o.get("output", 128)
        prompt = o.get("prompt", 512)
        from ifsim.serving.client import request_samples

        peak = x.peak.total
        req = request_samples(x, output)
        elapsed = max(a["completion_ms"] for a in req)
        input_tps = 1000 * len(req) * prompt / elapsed
        m = x.extensions
    else:
        req = x.requests
        if not req:
            raise Incompatible("empty request trace")
        elapsed = x.elapsed_ms
        peak = x.peak_bytes
        input_tps = 1000 * sum(r["prompt"] for r in req) / elapsed
        m = x.metrics
    if not m.get("tokens", {}).get("met", True):
        failures.append("token_slo")
    if (x.mixed_max_ms or 0) > limits.get("max_mixed_ms", float("inf")):
        failures.append("max_mixed_ms")
    yield sample(
        req,
        elapsed,
        cards,
        price,
        len(req),
        1000 * len(req) / elapsed,
        input_tps,
        x.output_tps,
        peak,
        limits,
        failures,
    )


def sample(
    req,
    elapsed,
    cards,
    price,
    good,
    rate,
    inputs,
    outputs,
    peak,
    limits,
    failures,
    check_max=True,
    latencies=None,
    extra_cost=0,
):
    from ifsim.validation.workload import intervals

    ttft = distribution(r["ttft_ms"] for r in req)
    tpot = distribution(r.get("tpot_ms", r.get("max_gap_ms")) for r in req)
    row = dict(
        **intervals(req),
        ttft_ms=ttft["max"],
        tpot_ms=tpot["max"] if tpot else 0,
        ttft_p99_ms=ttft["p99"],
        tpot_p99_ms=tpot["p99"] if tpot else 0,
        latency_p99_ms=distribution(
            latencies if latencies is not None else (r["latency_ms"] for r in req)
        )["p99"],
        peak_bytes=peak,
        input_tps=inputs,
        output_tps=outputs,
        good_qps=rate,
        cost_per_good=(price * cards * elapsed / 3600000 + extra_cost) / good
        if good
        else None,
        failures=failures,
    )
    for k, cap in limits.items():
        if k == "max_itl_ms" and row["itl_ms"] is None:
            if row["tpot_samples"]:
                failures.append("itl_unavailable")
            continue
        if k in ("max_tpot_ms", "max_ttft_ms") and not check_max:
            continue
        if (
            k.startswith("max_")
            and k[4:] in row
            and (row[k[4:]] is None or row[k[4:]] > cap + 1e-9)
        ):
            failures.append(k)
    return row


def plans(values, cards, traffic, options):
    dims = [
        options.pop(k + "_sizes", None)
        for k in ("tp", "pp", "dp", "ep", "cp", "pcp", "dcp")
    ]
    if values is not None:
        if any(axis is not None for axis in dims):
            raise ValueError("choose plans or parallel axes")
        return [p if isinstance(p, Plan) else Plan(**p) for p in values]
    div = [i for i in range(1, cards + 1) if cards % i == 0]
    if any(x is not None and not x for x in dims):
        raise ValueError("empty parallel axis")
    axes = [
        x or (div if i < 2 else [None] if i == 2 else [1]) for i, x in enumerate(dims)
    ]
    out = []
    for t, p, d, e, c, h, k in product(*axes):
        width = t * p * e * c * h
        dimensions(tp=t, pp=p, ep=e, cp=c, pcp=h, dcp=k)
        if d is None:
            d = 1 if traffic else max(1, cards // width)
        out.append(Plan(t, p, d, e, 1, c, h, k))
    return out


def dominates(x, y, keys):
    return all((x[k] <= y[k] if k in MINIMIZE else x[k] >= y[k]) for k in keys) and any(
        x[k] != y[k] for k in keys
    )


def certify(
    model,
    cards,
    *,
    certify,
    batches=None,
    objective="throughput",
    max_ttft_ms=None,
    max_tpot_ms=None,
    max_mixed_ms=None,
    traffic=None,
    qps_values=None,
    chunk_sizes=None,
    holdout_seeds=(),
    **options,
):
    from .evaluate import predict
    from ifsim.model.draft import pool_cards
    from inspect import signature

    dimensions(cards=cards)
    cfg = dict(certify)
    log = cfg.pop("log", [])
    billing = cfg.pop("billing", {} if objective == "good_token_throughput" else None)
    from .billing import (
        METRICS,
        measure,
        qualify as charge,
        settings as billing_settings,
    )

    if billing is not None:
        billing = billing_settings(billing)
    elif objective in ("energy", "cost_per_token", "energy_per_token"):
        raise ValueError("objective requires billing")
    keep = cfg.pop("keep", None)
    if keep is not None:
        dimensions(keep=keep)
    from ifsim.validation.workload import Workload, qualify

    variants = cfg.pop("variants", {"default": {}})
    from .screening import Screening

    screen = cfg.pop("screening", None)
    if screen is not None:
        if not isinstance(screen, dict):
            raise ValueError("expected screening settings")
        screen = Screening(**screen)
    blind = cfg.pop("blind", None)
    from ifsim.validation.blind import Blind, seeds

    if "stress_seeds" in cfg:
        if holdout_seeds:
            raise ValueError("stress_seeds replaces holdout_seeds")
        holdout_seeds = seeds(cfg.pop("stress_seeds"))
    if blind is not None:
        if not traffic or not isinstance(blind, dict) or "seeds" not in blind:
            raise ValueError("blind requires open traffic and independent seeds")
        blind = Blind(**blind)
        if blind.reference is not None and blind.reference not in variants:
            raise ValueError("unknown blind reference")
    workload = Workload(**cfg.pop("workload", {}))
    from .pricing import Missing, names, origin

    stability = cfg.pop("stability", None)
    if stability is not None:
        from ifsim.validation.stability import Stability

        if not traffic:
            raise ValueError("stability requires open traffic")
        stability = Stability(**stability)
    evidence = cfg.pop("evidence", ())
    required = names(cfg.pop("required", ()))
    if set(workload.downgraded_variants) - set(variants):
        raise ValueError("unknown downgraded variant")
    cases = cfg.pop("cases", {})
    from .envelope import scenarios, vary, report as envelope

    points = scenarios(cfg.pop("sensitivity", None))
    only = cfg.pop("pareto", False)
    uncertainty = cfg.pop("uncertainty", None)
    if uncertainty is not None and (not traffic or not isinstance(uncertainty, dict)):
        raise ValueError("uncertainty requires open traffic and settings")
    multiple = cfg.pop("multiple", None)
    if multiple is not None:
        dimensions(multiple=multiple)
    traffic = TrafficConfig(**traffic) if isinstance(traffic, dict) else traffic
    override = "hourly" in cfg
    price = cfg.pop("hourly", traffic.gpu_hourly if traffic else 0)
    if billing is not None and override:
        billing.setdefault("hourly", price)
    if (
        not isfinite(price)
        or price < 0
        or objective == "cost"
        and not price
        and billing is None
    ):
        raise ValueError("provide a valid hourly price")
    limits = {
        k: v
        for k, v in dict(
            max_ttft_ms=max_ttft_ms, max_tpot_ms=max_tpot_ms, max_mixed_ms=max_mixed_ms
        ).items()
        if v is not None
    }
    for k in (
        "max_cost_per_good",
        "max_itl_ms",
        "max_ttft_p99_ms",
        "max_tpot_p99_ms",
        "max_latency_p99_ms",
        "max_peak_bytes",
    ):
        if k in cfg:
            limits[k] = cfg.pop(k)
    positive(**limits)
    if billing is not None:
        for k in METRICS:
            if "max_" + k in cfg:
                limits["max_" + k] = cfg.pop("max_" + k)
        positive(**limits)
    if "max_cost_per_good" in limits and not price and billing is None:
        raise ValueError("cost constraints require hourly")
    if "min_hit_rate" in cfg:
        limits["min_hit_rate"] = cfg.pop("min_hit_rate")
        if not traffic or not 0 <= limits["min_hit_rate"] <= 1:
            raise ValueError("hit rate requires open traffic")
    split = options.get("pd") is not None
    pooled = split or any(options.get(k) is not None for k in ("prefix_cache", "agent"))
    if pooled and max_mixed_ms is not None:
        raise ValueError("max_mixed_ms is unavailable for PD")
    if pooled and traffic and not split:
        raise ValueError("open pool scenarios require pd")
    agent = options.get("agent") is not None
    if traffic:
        if (
            multiple
            or (options.get("requests") and not split)
            or max_mixed_ms is not None
        ):
            raise ValueError("traffic owns arrivals and batches")
        if set(holdout_seeds) & set(traffic.seeds):
            raise ValueError("holdout overlaps training seeds")
        selection_seeds = list(traffic.seeds)
        traffic = replace(traffic, seeds=tuple(traffic.seeds) + tuple(holdout_seeds))
        if blind and set(blind.seeds) & set(traffic.seeds):
            raise ValueError("blind seeds overlap selection or stress seeds")
    elif qps_values is not None or holdout_seeds or objective == "sustainable_qps":
        raise ValueError("qps and seeds require traffic")
    if multiple and options.get("requests") is not None:
        raise ValueError("trace and closed-loop multiple conflict")
    if (
        not isinstance(variants, dict)
        or not isinstance(cases, dict)
        or any(not isinstance(v, dict) for v in (*variants.values(), *cases.values()))
    ):
        raise ValueError("variants and cases must be named settings")
    if not isinstance(only, bool):
        raise ValueError("pareto must be boolean")
    if any(
        set(v) & {"requests", "prompt", "output", "traffic", "closed_loop"}
        for v in variants.values()
    ):
        raise ValueError("variants may not change the workload")
    if any(set(v) & {"requests", "traffic", "closed_loop"} for v in cases.values()):
        raise ValueError("cases share the same arrivals")
    for v in (*variants.values(), *cases.values()):
        if "pd" in v and (not split or v["pd"] is None):
            raise ValueError(
                "specify the base pd deployment before sweeping pool layouts"
            )
        if "pd" in v:
            if isinstance(v["pd"], dict) and "request_count" in v["pd"]:
                raise ValueError("pd.request_count must be shared across variants")
            if not isinstance(v["pd"], dict):
                raise ValueError("use pd dictionaries to override deployment settings")
        if "agent" in v or ("prefix_cache" in v and not pooled):
            raise ValueError("pool variants must share the workload type")
    layouts = plans(cfg.pop("plans", None), cards, traffic or split, options)
    if (
        cfg
        or "base" in cases
        or not variants
        or not layouts
        or not isinstance(log, list)
        or objective not in OBJECTIVES
    ):
        raise ValueError("invalid certification settings")
    allowed = {
        k
        for k in signature(predict).parameters
        if not k.startswith("_") and k not in ("model", "plan")
    } | {
        "experiment",
        "pp_depths",
        "theory",
        "token_slo",
        "review_decode",
        "integrated",
    }
    # CLI includes empty values for all its optional search axes.
    options = {k: v for k, v in options.items() if k in allowed or v is not None}
    for extra in (options, *variants.values(), *cases.values()):
        unknown = extra.keys() - allowed
        if unknown:
            raise ValueError(
                "unsupported certification options: " + str(sorted(unknown))
            )
    if set(points) & set(cases):
        raise ValueError("ambiguous sensitivity case")
    cases = {"base": {}, **cases, **{k: {} for k in points}}
    durations = {}
    if stability:
        durations = stability.expand(cases, traffic.duration_ms)
    rates = qps_values if qps_values is not None else [traffic.qps if traffic else None]
    chunks = (
        chunk_sizes if chunk_sizes is not None else [options.get("prefill_chunk_size")]
    )
    if not rates or not chunks or (batches is not None and not batches):
        raise ValueError("empty search axis")
    if (
        any("prefill_chunk_size" in x for x in (*variants.values(), *cases.values()))
        and chunk_sizes is not None
    ):
        raise ValueError("choose chunk_sizes or variant chunk settings")
    # ContextVar.get(default) distinguishes omission from an explicit False/None.
    # Only the former gets automatic pricing for certification.
    options["integrated"] = current(True)
    metric = OBJECTIVES[objective]
    winners = []
    start = len(log)
    detailed = {}

    def assess(x, inputs, variant):
        caps = (
            limits
            if billing is None
            else {k: v for k, v in limits.items() if k != "max_cost_per_good"}
        )
        rows = list(summaries(x, inputs, cards, price, caps))
        if billing is not None:
            charge(x, rows, metric, limits)
        qualify(x, inputs, rows, workload, variant)
        from .fine_gate import failures as fine_failures

        fine_errors = fine_failures(x)
        if fine_errors:
            for row in rows:
                row["failures"].extend(fine_errors)
        if stability:
            stability.check(x, rows)
        if traffic and not x.metrics.get("tokens", {}).get("met", True):
            for item in rows:
                item["failures"].append("token_slo")
        return rows

    def evaluate(plan, inputs):
        if billing is not None:
            return measure(
                lambda: predict(model, plan, **inputs), inputs, billing, cards
            )
        if not agent or traffic:
            return predict(model, plan, **inputs)
        from .pool_certificate import capture

        token = capture.set(True)
        try:
            return predict(model, plan, **inputs)
        finally:
            capture.reset(token)

    def ordering(item):
        w = item[0]["worst"]
        return (
            w[metric] * (1 if metric in MINIMIZE else -1),
            -w["good_qps"],
            w["latency_p99_ms"],
            w["peak_bytes"],
        )

    seen = set()
    recipes = {}
    axes = product(layouts, variants, batches or [None], rates, chunks)
    static = not (traffic or pooled or multiple or options.get("requests"))
    grid = (
        screen.order(
            axes,
            model,
            options,
            variants,
            cards,
            limits,
            static,
            chunk_sizes is not None,
        )
        if screen
        else ((item, None) for item in axes)
    )
    evaluated = 0
    for (plan, v, b, qps, chunk), screening in grid:
        p = replace(plan, batch=b) if b is not None else plan
        if (p, v, qps, chunk) in seen:
            continue
        seen.add((p, v, qps, chunk))
        record = dict(
            plan=vars(p).copy(), variant=v, qps=qps, chunk=chunk, cases={}, reasons=[]
        )
        log.append(record)
        if screen:
            record["screening"] = screening
            screening.update(qps=qps, concurrency=p.requests)
            if agent and not traffic:
                screening["concurrency"] = None
            if "proof" in screening:
                record.update(status="pruned", reasons=[screening["proof"]["source"]])
            elif screening.get("pending"):
                record["status"] = "pending"
        if traffic:
            record["seed_groups"] = dict(
                selection=selection_seeds, stress=list(holdout_seeds)
            )
        base = None
        for name, changes in cases.items():
            opts = settings(options, variants[v], changes)
            if traffic or pooled:
                record.setdefault("targets", {})[name] = constrain_targets(opts, limits)
            if chunk_sizes is not None:
                opts["prefill_chunk_size"] = chunk
            if traffic:
                opts["traffic"] = replace(
                    traffic,
                    qps=qps,
                    duration_ms=durations.get(name, traffic.duration_ms),
                )
            elif multiple and not pooled:
                opts.update(
                    requests=[
                        Request(
                            str(i), opts.get("prompt", 512), opts.get("output", 128)
                        )
                        for i in range(multiple * p.requests)
                    ],
                    closed_loop=True,
                )
            elif not pooled and opts.get("requests") is None:
                opts["exact_decode"] = True
            if name in points:
                opts = vary(opts, *points[name])
            spec = (opts.get("experiment") or {}).get("speculation") or {}
            if "seeds" in spec:
                raise ValueError("use traffic.seeds for paired scenarios")
            need = p.cards * (traffic.max_replicas if traffic else 1) + (
                pool_cards(spec["draft_pool"]) if "draft_pool" in spec else 0
            )
            if pooled:
                from .pool_certificate import configure

                need = configure(opts, p, multiple, limits) + (
                    pool_cards(spec["draft_pool"]) if "draft_pool" in spec else 0
                )
                if name == "base":
                    record.update(cards=need)
            if blind:
                recipes[p, v, qps, chunk, name] = opts, need
            if screen and record.get("status"):
                if split and not traffic and name == "base" and not agent:
                    screening["concurrency"] = opts["pd"].concurrency or p.requests
                continue
            evaluated += 1
            try:
                if need > cards:
                    raise Incompatible("inventory")
                validate(model, p)
                r = evaluate(p, opts)
                provenance = (
                    "case"
                    if "integrated" in changes
                    else "variant"
                    if "integrated" in variants[v]
                    else "certify.default"
                    if origin.get() == "omitted"
                    else origin.get()
                )
                if hasattr(r, "pricing"):
                    r.pricing.update(
                        source=provenance,
                        missing=sorted(set(required) - set(r.pricing["applied"])),
                    )
                    record.setdefault("pricing", {})[name] = r.pricing
                    r.pricing["missing"].extend(r.pricing["uncovered"])
                    from .evidence_api import require

                    contract = require(
                        r.pricing, evidence, seeds=traffic.seeds if traffic else ()
                    )
                    r.pricing["evidence_contract"] = contract["normalized"]
                    r.pricing["missing"].extend(contract["failures"])
                    if r.pricing["missing"]:
                        raise Missing(r.pricing)
                elif required or evidence:
                    raise Missing(dict(missing=list(required), source=provenance))
                if getattr(r, "cards", 0) > cards:
                    raise Incompatible("inventory")
                if name == "base":
                    base, base_inputs = r, opts
                results = assess(r, opts, v)
                if name in points and points[name][0] == "hit_rate":
                    for score in results:
                        req = [
                            a
                            for a in getattr(r, "requests", ())
                            if not traffic
                            or a.get("seed") == score.get("seed")
                            and traffic.warmup_ms <= a["arrival_ms"] < traffic.horizon
                            and a.get("status", "completed") == "completed"
                        ]
                        if opts.get("traffic") or opts.get("prefix_cache"):
                            denom = sum(
                                a.get("prompt", a.get("prompt_tokens", 0)) for a in req
                            )
                            hits = sum(
                                a.get("cache_hit_tokens", a.get("cached_tokens", 0))
                                for a in req
                            )
                            score["effective_hit_rate"] = (
                                hits / denom if denom else None
                            )
                        else:
                            score["effective_hit_rate"] = opts[
                                "cached_tokens"
                            ] / opts.get("prompt", 512)
                if screen and name == "base":
                    screening["method"] = "all_positions" if static else "event_replay"
                    if "midpoint_tps" in screening:
                        screening["error_tps"] = (
                            r.output_tps - screening["midpoint_tps"]
                        )
                    if static:
                        screening["decode_positions"] = len(r.decode_intervals)
            except (Incompatible, UnsupportedPrecision) as error:
                if isinstance(error, Missing):
                    record.setdefault("pricing", {})[name] = error.report
                results = [dict(failures=[str(error)])]
            for row in results:
                if traffic:
                    row["holdout"] = row.get("seed") in holdout_seeds
                record["reasons"].extend(f"{name}/{why}" for why in row["failures"])
            record["cases"][name] = results
        if record.get("status") in ("pending", "pruned"):
            continue
        if record["reasons"]:
            record.update(status="rejected")
            continue
        samples = [x for results in record["cases"].values() for x in results]
        keys = (
            "output_tps",
            "input_tps",
            "good_qps",
            "ttft_ms",
            "tpot_ms",
            "latency_p99_ms",
            "peak_bytes",
            "cost_per_good",
        )
        if billing is not None:
            keys = (
                tuple(k for k in keys if k != "cost_per_good")
                + METRICS
                + ("good_token_tps",)
            )
        worst = {
            k: (
                (max if k in MINIMIZE else min)(x[k] for x in samples)
                if all(x[k] is not None for x in samples)
                else None
            )
            for k in keys
        }
        if billing is not None:
            record["binding"] = {
                k: [
                    dict(case=name, seed=x.get("seed"))
                    for name, rows in record["cases"].items()
                    for x in rows
                    if x[k] == worst[k]
                ]
                for k in keys
                if worst[k] is not None
            }
        concurrency = p.requests
        if split and not traffic and base.pd.concurrency is not None:
            concurrency = base.pd.concurrency
        if agent and not traffic:
            concurrency = base.metrics["monte_carlo"]["concurrency"]
        worst.update(concurrency=concurrency, qps=qps)
        pricing_rows = record.get("pricing", {})
        fine_rows = {
            name: value
            for name, value in pricing_rows.items()
            if isinstance(value, dict) and value.get("fine_contract") is not None
        }
        if fine_rows:
            replay_rows = {
                name: value.get("fine_event_replay", {})
                for name, value in fine_rows.items()
                if value.get("fine_event_replay", {}).get("enabled")
            }
            record["evidence_contract"] = {
                "source": "unified_planner_evidence",
                "scenarios": tuple(sorted(fine_rows)),
                "event_replay": bool(replay_rows),
                "event_replay_scenarios": tuple(sorted(replay_rows)),
                "fine_robust": {
                    name: value.get("fine_robust", {}) for name, value in fine_rows.items()
                },
                "fine_search": {
                    name: value.get("fine_search", {}) for name, value in fine_rows.items()
                },
                "fine_event_replay": replay_rows,
            }
            from .evidence_api import aggregate

            record["evidence_contract"]["aggregate"] = aggregate(fine_rows)
            from .evidence_api import aggregate_failures

            record["evidence_contract"]["failures"] = aggregate_failures(fine_rows)
        record.update(worst=worst, status="accepted")
        winners.append((record, (p, base_inputs)))
        detailed[id(record)] = (record, base)
        if keep is not None and len(detailed) > keep:
            last = sorted(detailed.values(), key=ordering)[-1][0]
            del detailed[id(last)]
    if uncertainty is not None:
        from ifsim.validation.paired import describe

        describe(log[start:], uncertainty, variants)
        winners = [(row, r) for row, r in winners if not row["reasons"]]
    keys = {"output_tps", "latency_p99_ms", "peak_bytes", "good_qps", metric}
    if billing is not None:
        for k in ("cost_per_good", "joules_per_good"):
            if all(r["worst"][k] is not None for r, _ in winners):
                keys.add(k)
    elif price:
        keys.add("cost_per_good")
    for row, r in winners:
        row["pareto"] = not any(
            dominates(other["worst"], row["worst"], keys) for other, _ in winners
        )
    selected = [
        pair for pair in sorted(winners, key=ordering) if pair[0]["pareto"] or not only
    ][:keep]
    envelope(log[start:], points, metric, metric in MINIMIZE)
    review = {}
    if screen:
        from .screening import summarize

        review = summarize(log[start:])
        for item in log[start:]:
            item["coverage"] = review
    if selected and blind:
        from ifsim.validation.blind import evaluate as evaluate_blind
        from .pricing import plain

        selected[0][0]["blind"] = evaluate_blind(
            blind,
            selected[0],
            recipes,
            evaluate,
            assess,
            required,
            dict(
                model=plain(model),
                cards=cards,
                limits=limits,
                billing=billing,
                objective=objective,
                evidence=evidence,
                workload=plain(workload),
                required=required,
            ),
        )
    if stability:
        stability.bounds(log[start:])
    output = []
    for row, (p, inputs) in selected:
        saved = detailed.get(id(row))
        if saved:
            r = saved[1]
        else:
            # A bound on the uncertainty interval or a Pareto filter may
            # remove a higher-ranked entry after the ordinary SLO gates.
            r = evaluate(p, inputs)
            fresh = assess(r, inputs, row["variant"])
            if traffic:
                for item in fresh:
                    item["holdout"] = item.get("seed") in holdout_seeds
            if fresh != row["cases"]["base"]:
                raise ValueError("selected plan changed during deterministic replay")
        output.append(r)
        target = r.metrics if hasattr(r, "metrics") else r.extensions
        target["certificate"] = dict(
            **row,
            objective=objective,
            exhaustive=not review.get("pending"),
            candidates=len(log) - start,
            accepted=len(winners),
            evaluations=evaluated,
            pareto_axes=sorted(keys),
            inventory=cards,
            **(
                {"keep": keep, "returned": len(selected), "replayed": saved is None}
                if keep is not None
                else {}
            ),
        )

    return output
