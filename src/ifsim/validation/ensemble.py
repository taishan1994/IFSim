"""Paired whole-trace Monte Carlo with deterministic seed bootstrap."""

import itertools
from dataclasses import replace
from random import Random
from statistics import fmean

from ifsim.serving.continuous import distribution


def resample(trace, config, seed):
    from math import isfinite

    from ifsim.serving.continuous import Request

    if isinstance(config, dict) and set(config) == {"schedule"}:
        from ..serving.workloads import piecewise

        advance = piecewise(config["schedule"])
        rng = Random(f"arrivals/{seed}")
        t = 0
        result = []
        for i, r in enumerate(trace):
            t = advance(t, rng.expovariate(1)) if i else 0
            result.append(
                replace(Request(**r) if isinstance(r, dict) else r, arrival_ms=t)
            )
        return result
    if not isinstance(config, dict) or set(config) - {"process", "qps", "burst_size"}:
        raise ValueError("invalid arrivals configuration")
    process = config.get("process", "poisson")
    group = config.get("burst_size", 1)
    rate = config.get("qps")
    if process not in ("poisson", "burst", "regular", "bootstrap"):
        raise ValueError("unknown arrival process")
    if type(group) is not int or group < 1 or (process != "burst" and group != 1):
        raise ValueError("burst_size requires burst arrivals")
    if process != "bootstrap" and (
        type(rate) not in (float, int) or not isfinite(rate) or rate <= 0
    ):
        raise ValueError("positive finite arrival qps required")
    if process == "bootstrap" and rate is not None:
        raise ValueError("bootstrap uses empirical gaps")
    rng = Random(f"arrivals/{seed}")
    items = [Request(**r) if isinstance(r, dict) else r for r in trace]
    stamps = sorted(r.arrival_ms for r in items)
    gaps = [b - a for a, b in itertools.pairwise(stamps)]
    t = 0.0
    rows = []
    for i, r in enumerate(items):
        if i and i % group == 0:
            if process == "bootstrap":
                t += rng.choice(gaps)
            elif process == "regular":
                t += 1000 / rate
            else:
                t += rng.expovariate(rate / (group * 1000))
        rows.append(replace(r, arrival_ms=t))
    return rows


def workload_rows(trace, config, seed):
    from ifsim.serving.continuous import Request
    from ifsim.hardware.core import dimensions
    from ifsim.serving.traffic import Length

    if (
        not trace
        or not isinstance(config, dict)
        or set(config)
        - {"count", "prompt", "output", "length_correlation", "lag_correlation"}
    ):
        raise ValueError(
            "expected request templates and count/prompt/output distributions"
        )

    def draw(key, default, index=0, u=None):
        law = config.get(key, default)
        rng = Random(f"workload/{seed}/{key}/{index}")
        if isinstance(law, dict):
            if set(law) == {"uniform"}:
                lo, hi = law["uniform"]
                dimensions(minimum=lo, maximum=hi)
                if lo > hi:
                    raise ValueError("inverted uniform bounds")
                if u is not None:
                    return min(hi, lo + int(u * (hi - lo + 1)))
                return rng.randint(lo, hi)
            if set(law) - {"minimum", "maximum", "alpha"} or not {
                "minimum",
                "maximum",
            } <= set(law):
                raise ValueError("invalid Pareto distribution")
            dist = Length(**law)
            if u is not None:
                mass = 1 - (dist.minimum / (dist.maximum + 1)) ** dist.alpha
                return min(
                    dist.maximum,
                    int(
                        dist.minimum
                        * (1 - min(u, 1 - 1e-15) * mass) ** (-1 / dist.alpha)
                    ),
                )
            return dist.sample(rng)
        if isinstance(law, (tuple, list)):
            if not law:
                raise ValueError("empty empirical distribution")
            for v in law:
                dimensions(value=v)
            return (
                rng.choice(law)
                if u is None
                else sorted(law)[min(len(law) - 1, int(u * len(law)))]
            )
        dimensions(value=law)
        return law

    templates = [Request(**r) if isinstance(r, dict) else r for r in trace]
    rows = []
    from ..serving.workloads import uniforms

    n = draw("count", len(trace))
    pairs = (
        uniforms(config, seed, n)
        if {"length_correlation", "lag_correlation"} & set(config)
        else [(None, None)] * n
    )
    for i, (u, v) in enumerate(pairs):
        r = templates[i % len(trace)]
        key = r.id if i < len(trace) else f"{r.id}/{i}"
        rows.append(
            replace(
                r,
                id=key,
                prompt=draw("prompt", r.prompt, i, u),
                output=draw("output", r.output, i, v),
            )
        )
    return rows


def ensemble(predict, model, plan, options, experiment):
    spec = dict(experiment["speculation"])
    seeds = spec.pop("seeds")
    if (
        "seed" in spec
        or not isinstance(seeds, (list, tuple))
        or not seeds
        or any(type(n) is not int for n in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("use distinct integer seeds instead of seed")
    dynamic = options.get("requests") is not None
    experiment = dict(experiment)
    check=experiment.pop("audit",False)
    if type(check) is not bool:
        raise ValueError("audit expects a boolean")
    arrivals = experiment.pop("arrivals", None)
    workload = experiment.pop("workload", None)
    if workload is not None and (
        not dynamic or ("count" in workload and "request_paths" in spec)
    ):
        raise ValueError(
            "random workload needs requests and random counts require a shared acceptance model"
        )
    if arrivals is not None and (not dynamic or options.get("closed_loop")):
        raise ValueError("random arrivals require open requests")
    if not dynamic and "request_paths" not in spec:
        if "acceptance" not in spec or "paths" in spec or "accepted" in spec:
            raise ValueError("provide acceptance or request_paths for sampling")
        spec["request_paths"] = [{"acceptance": spec.pop("acceptance")}] * plan.batch
    runs = []
    for seed in seeds:
        opts = dict(
            options, experiment=dict(experiment, speculation=dict(spec, seed=seed))
        )
        opts["token_slo"] = options.get("token_slo") or {}
        if workload is not None:
            opts["requests"] = workload_rows(options["requests"], workload, seed)
        if arrivals is not None:
            opts["requests"] = resample(opts["requests"], arrivals, seed)
        runs.append(predict(model, plan, **opts))

    def report(r):
        return r.metrics if dynamic else r.extensions

    def span(r):
        return r.elapsed_ms if dynamic else r.extensions["pipeline"]["ms"]

    data = [
        {
            "seed": s,
            "elapsed_ms": span(r),
            "ttft_ms": r.ttft_ms,
            "tpot_ms": r.tpot_ms,
            "output_tps": r.output_tps,
            "tokens": report(r)["tokens"],
            "fits": r.fits,
            "rounds": report(r)["speculation"]["rounds"],
        }
        for s, r in zip(seeds, runs)
    ]
    from .contracts import capture_run
    for item, run in zip(data, runs):
        capture_run(run, options, item)
    if dynamic:
        for item, run in zip(data, runs):
            item.update(
                request_count=len(run.requests),
                lengths={r["id"]: [r["prompt"], r["output"]] for r in run.requests},
                input_tokens=sum(r["prompt"] for r in run.requests),
                output_tokens=sum(r["output"] for r in run.requests),
                arrival_ms={r["id"]: r["arrival_ms"] for r in run.requests},
                queue_ms=run.metrics["queue_ms"]["mean"],
                p99_latency_ms=run.metrics["latency_ms"]["p99"],
                peak_bytes=run.peak_bytes,
                preemptions=run.preemptions,
                recomputed_tokens=run.recomputed_tokens,
                dma=run.metrics["pipeline"]["dma"],
                max_inflight=run.metrics["pipeline"]["max_inflight"],
                draft_ms=run.metrics["speculation"]["draft_ms"],
                discarded=run.metrics["speculation"]["discarded"],
            )
    stats = {
        key: distribution(x[key] for x in data)
        for key in ("elapsed_ms", "ttft_ms", "tpot_ms", "output_tps")
    }
    if dynamic:
        for key in (
            "queue_ms",
            "p99_latency_ms",
            "request_count",
            "input_tokens",
            "output_tokens",
        ):
            stats[key] = distribution(x[key] for x in data)
    duration = stats["elapsed_ms"]["mean"]

    def pooled(items):
        return sum(
            1000 * x["output_tokens"] if dynamic else x["output_tps"] * x["elapsed_ms"]
            for x in items
        ) / sum(x["elapsed_ms"] for x in items)

    rate = pooled(data)
    ci = {}
    if len(runs) > 1:
        rng = Random(0)
        for key, dist in stats.items():
            if not dist:
                continue
            if key == "output_tps":
                values = sorted(
                    pooled(rng.choices(data, k=len(data))) for _ in range(1000)
                )
            else:
                samples = [x[key] for x in data if x[key] is not None]
                values = sorted(
                    fmean(rng.choices(samples, k=len(samples))) for _ in range(1000)
                )
            ci[key] = [values[24], values[974]]
    rep = min(range(len(runs)), key=lambda i: abs(span(runs[i]) - duration))
    r = runs[rep]
    result = dict(report(r))
    result["monte_carlo"] = {
        "arrivals": arrivals,
        "workload": workload,
        "runs": data,
        "stats": stats,
        "ci95": ci,
        "trace_seed": seeds[rep],
        "pooled_tps": rate,
    }
    if check:
        from . import audit
        result["monte_carlo"]["audits"]={str(seed):audit(x) for seed,x in zip(seeds,runs)}
    from .metrics import token_metrics

    rows = []
    for x in runs:
        if dynamic:
            rows.extend(x.requests)
        else:
            rows.extend(
                {"token_ms": times, "ttft_ms": times[0]}
                for times in x.extensions["pipeline"]["token_ms"]
            )
    result["tokens"] = dict(
        token_metrics(rows, {}),
        by_seed={str(x["seed"]): x["tokens"] for x in data},
        met=all(x["tokens"]["met"] for x in data),
    )
    updates = {
        "ttft_ms": stats["ttft_ms"]["mean"],
        "tpot_ms": stats["tpot_ms"]["mean"] if stats["tpot_ms"] else None,
        "output_tps": rate,
        "fits": all(x.fits for x in runs),
    }
    if dynamic:
        from collections import Counter

        for key, unit in [
            ("ttft_slo", "requests"),
            ("tpot_slo", "intervals"),
            ("joint_slo", None),
        ]:
            if not getattr(r, key):
                continue
            reports = {str(seed): getattr(run, key) for seed, run in zip(seeds, runs)}
            total = dict(
                getattr(r, key),
                by_seed=reports,
                met=all(v["met"] for v in reports.values()),
            )
            if unit:
                n = sum(v[unit] for v in reports.values())
                missed = sum(v["missed"] for v in reports.values())
                total[unit] = n
                total.update(missed=missed, attainment=1 - missed / n if n else None)
                if unit == "intervals":
                    total["actions"] = dict(
                        sum(
                            (Counter(v["actions"]) for v in reports.values()), Counter()
                        )
                    )
            else:
                failed = [
                    {"seed": int(s), "id": k}
                    for s, v in reports.items()
                    for k in v["failed_requests"]
                ]
                total.update(
                    failed_requests=failed, attainment=1 - len(failed) / len(rows)
                )
            updates[key] = total
        for key in (
            "queue_ms",
            "wait_ms",
            "latency_ms",
            "ttft_ms",
            "tpot_ms",
            "itl_ms",
        ):
            if key in result:
                result[key] = (
                    result["tokens"]["itl_ms"]
                    if key == "itl_ms"
                    else distribution(row[key] for row in rows)
                )
        if workload is not None:
            updates["ttft_ms"] = result["ttft_ms"]["mean"]
            updates["tpot_ms"] = (result["tpot_ms"] or {}).get("mean")
            total = sum(x["elapsed_ms"] for x in data)
            result["monte_carlo"].update(
                input_tps=1000 * sum(x["input_tokens"] for x in data) / total,
                qps=1000 * len(rows) / total,
            )
        return replace(
            r,
            **updates,
            metrics=result,
            elapsed_ms=duration,
            peak_bytes=max(x.peak_bytes for x in runs),
            mixed_max_ms=max(
                (x.mixed_max_ms for x in runs if x.mixed_max_ms is not None),
                default=None,
            ),
        )
    return replace(
        r,
        **updates,
        extensions=result,
        combined_output_tps=rate,
        decode_intervals=tuple(map(fmean, zip(*(x.decode_intervals for x in runs)))),
    )
