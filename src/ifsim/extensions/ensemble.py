"""Paired whole-trace Monte Carlo with deterministic seed bootstrap."""

from dataclasses import replace
from random import Random
from statistics import fmean

from ..continuous import distribution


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
    if dynamic:
        for item, run in zip(data, runs):
            item.update(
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
    duration = stats["elapsed_ms"]["mean"]
    volume = span(runs[0]) * runs[0].output_tps
    rate = volume / duration
    ci = {}
    if len(runs) > 1:
        rng = Random(0)
        for key, dist in stats.items():
            if not dist:
                continue
            samples = [x["elapsed_ms" if key == "output_tps" else key] for x in data]
            means = [fmean(rng.choices(samples, k=len(samples))) for _ in range(1000)]
            values = (
                sorted(volume / v for v in means)
                if key == "output_tps"
                else sorted(means)
            )
            ci[key] = [values[24], values[974]]
    rep = min(range(len(runs)), key=lambda i: abs(span(runs[i]) - duration))
    r = runs[rep]
    result = dict(report(r))
    result["monte_carlo"] = {
        "runs": data,
        "stats": stats,
        "ci95": ci,
        "trace_seed": seeds[rep],
        "pooled_tps": rate,
    }
    from . import token_metrics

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
        for key in ("latency_ms", "ttft_ms", "tpot_ms", "itl_ms"):
            if result.get(key):
                result[key] = (
                    result["tokens"]["itl_ms"]
                    if key == "itl_ms"
                    else distribution(row[key] for row in rows)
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
