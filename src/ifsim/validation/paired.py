"""Resample whole arrival/acceptance seeds, keeping candidate pairs together."""

from collections import defaultdict
from math import ceil
from random import Random
from statistics import fmean
from ifsim.hardware.core import dimensions

METRICS = (
    "good_qps",
    "output_tps",
    "ttft_ms",
    "tpot_ms",
    "latency_p99_ms",
    "cost_per_good",
    "joules_per_good",
    "joules_per_token",
    "cost_per_token",
    "queue_trend",
    "drain_ms",
    "loss_rate",
)


def resample(rows, *, confidence=0.95, draws=1000, seed=0):
    dimensions(draws=draws)
    if type(seed) is not int or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap settings")
    ordered = sorted(rows, key=lambda r: r["seed"])
    ids = [r["seed"] for r in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError("replicate seeds must be distinct")
    out = dict(seeds=ids, n=len(ids), confidence=confidence, draws=draws, metrics={})
    if len(ids) < 2:
        return dict(out, status="insufficient_seeds")
    metrics = [k for k in METRICS if all(r.get(k) is not None for r in ordered)]
    rng = Random(seed)
    samples = defaultdict(list)
    for _ in range(draws):
        chosen = rng.choices(ordered, k=len(ids))
        for k in metrics:
            samples[k].append(fmean(r[k] for r in chosen))

    def percentile(x, q):
        return x[max(0, ceil(q * draws) - 1)]

    alpha = (1 - confidence) / 2
    for k in metrics:
        dist = sorted(samples[k])
        out["metrics"][k] = dict(
            mean=fmean(r[k] for r in ordered),
            low=percentile(dist, alpha),
            high=percentile(dist, 1 - alpha),
        )
    return dict(out, status="estimated" if metrics else "unavailable")


def describe(records, config, variants):
    options = dict(config)
    reference = options.pop("reference", next(iter(variants)))
    if reference not in variants:
        raise ValueError("unknown reference variant")
    floors = options.pop("lower", {})
    ceilings = options.pop("upper", {})
    if set(floors) - {"output_tps", "good_qps"} or set(ceilings) - set(METRICS[2:]):
        raise ValueError("unknown interval constraint")
    from ifsim.hardware.core import positive

    positive(**floors, **ceilings)

    def key(r):
        return tuple(sorted(r["plan"].items())), r["qps"], r["chunk"]

    refs = {key(r): r for r in records if r["variant"] == reference}
    for item in records:
        if item["status"] in ("pending","pruned"):
            continue
        paired = item["uncertainty"] = dict(reference=reference, cases={})
        for name, rows in item["cases"].items():
            base = {r.get("seed"): r for r in refs[key(item)]["cases"].get(name,())}
            results = paired["cases"][name] = {}
            for held in (False, True):
                selected = [
                    r
                    for r in rows
                    if r.get("seed") is not None and r["holdout"] == held
                ]
                if not selected:
                    continue
                absolute = resample(selected, **options)
                cohort = results["holdout" if held else "train"] = dict(
                    estimate=absolute
                )
                for k, limit in floors.items():
                    if absolute["metrics"].get(k, {}).get("low", float("-inf")) < limit:
                        item["reasons"].append(name + "/lower_" + k)
                for k, limit in ceilings.items():
                    if absolute["metrics"].get(k, {}).get("high", float("inf")) > limit:
                        item["reasons"].append(name + "/upper_" + k)
                if not all(r["seed"] in base for r in selected):
                    cohort["delta"] = dict(status="unpaired")
                    continue
                differences = []
                for r in selected:
                    b = base[r["seed"]]
                    differences.append(
                        dict(
                            seed=r["seed"],
                            **{
                                k: r[k] - b[k]
                                for k in METRICS
                                if r.get(k) is not None and b.get(k) is not None
                            },
                        )
                    )
                cohort["delta"] = resample(differences, **options)
        if item["reasons"]:
            item["status"] = "rejected"
