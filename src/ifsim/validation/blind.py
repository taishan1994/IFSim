"""Evaluate a frozen plan on disjoint trajectories, after all selection gates."""

from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite
from .paired import METRICS, resample
from ifsim.hardware.core import dimensions
from ifsim.hardware.device import UnsupportedPrecision
from ifsim.serving.schedule import Incompatible


def seeds(seq):
    if (
        not isinstance(seq, (tuple, list))
        or any(type(v) is not int for v in seq)
        or len(set(seq)) != len(seq)
    ):
        raise ValueError("expected distinct integer replicate seeds")
    return tuple(seq)


@dataclass(frozen=True)
class Blind:
    seeds: tuple
    reference: str | None = None
    windows_ms: tuple = ()
    min_tail: int = 100
    draws: int = 1000
    confidence: float = 0.95
    seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, "seeds", seeds(self.seeds))
        if not self.seeds:
            raise ValueError("blind evaluation needs seeds")
        if any(
            type(w) not in (float, int) or not isfinite(w) or w <= 0
            for w in self.windows_ms
        ):
            raise ValueError("invalid observation window")
        object.__setattr__(self, "windows_ms", tuple(sorted(set(self.windows_ms))))
        dimensions(min_tail=self.min_tail)
        self.bootstrap([])

    def bootstrap(self, records):
        return resample(
            records, draws=self.draws, confidence=self.confidence, seed=self.seed
        )


def diagnostics(run, minimum):
    n = (run.get("latency_ms") or {}).get("count", 0)
    return dict(
        samples=n,
        tail_status="insufficient_samples" if n < minimum else "estimated",
        **{
            k: run[k]
            for k in (
                "arrivals",
                "completed_in_window",
                "counts",
                "backlog",
                "half_queue_means",
                "queue_trend",
                "drift",
                "end_ms",
                "drain_ms",
                "sustainable",
                "loss_rate",
                "good",
                "good_qps",
                "output_tps",
                "mean_queue",
                "backlog_slope_qps",
            )
        },
    )


def classify(rows, limit):
    """A finite-window diagnostic, never a proof of asymptotic stability."""
    if not rows or any(
        not r.get("samples") or "insufficient_window" in r["failures"] for r in rows
    ):
        return "insufficient_samples"
    if len(rows) < 2:
        return "single_window"
    if any(r["loss_rate"] for r in rows):
        return "loss_limited"
    growth = [max(r["queue_trend"], r["drift"]) > limit for r in rows]
    if all(growth[-2:]) and all(
        a["backlog"][1] < b["backlog"][1] for a, b in zip(rows, rows[1:])
    ):
        return "persistent_growth"
    if any(growth[:-1]) and not growth[-1]:
        return "transient_growth"
    return "no_growth_observed" if not any(growth) else "inconclusive"


def paired(rows, reference, cfg):
    other = {r["seed"]: r for r in reference}
    deltas = []
    for r in rows:
        b = other.get(r["seed"])
        if b is None or "arrivals" not in r or r["arrivals"] != b.get("arrivals"):
            return dict(status="unpaired")
        deltas.append(
            dict(
                seed=r["seed"],
                **{
                    k: r[k] - b[k]
                    for k in METRICS
                    if b.get(k) is not None and r.get(k) is not None
                },
            )
        )
    return cfg.bootstrap(deltas)


def evaluate(cfg, selected, recipes, execute, assess, required, context):
    """Only the first pick and an optional control at identical axes are evaluated."""
    from ifsim.planner.pricing import plain

    winner, (plan, inputs) = selected
    variant = winner["variant"]
    t = inputs["traffic"]
    frozen = dict(
        plan=vars(plan).copy(),
        variant=variant,
        qps=winner["qps"],
        chunk=winner["chunk"],
        **context,
    )
    keys = (
        (variant, cfg.reference)
        if cfg.reference is not None and cfg.reference != variant
        else (variant,)
    )
    book = {}
    for key in keys:
        for case in winner["cases"]:
            opts, need = recipes[plan, key, t.qps, winner["chunk"], case]
            book[key, case] = deepcopy(opts), need
    frozen["inputs"] = {
        case: plain(opts) for (k, case), (opts, _) in book.items() if k == variant
    }

    def probe(key, case, window):
        opts, need = book[key, case]
        result = []
        for seed in cfg.seeds:
            trial = dict(
                opts,
                traffic=replace(opts["traffic"], seeds=(seed,), duration_ms=window),
            )
            try:
                if need > context["cards"]:
                    raise Incompatible("inventory")
                x = execute(plan, trial)
                (row,) = assess(x, trial, key)
                missing = set(required) - set(
                    getattr(x, "pricing", {}).get("applied", ())
                )
                from ifsim.planner.evidence import missing as unmatched
                proof=getattr(x,"pricing",{})
                missing.update(proof.get("uncovered",()))
                if context.get("evidence"):
                    missing.update(unmatched(proof, context["evidence"],[seed]))
                if missing:
                    row["failures"].extend("missing:" + k for k in sorted(missing))
                (raw,) = x.metrics["runs"]
                row.update(diagnostics(raw, cfg.min_tail))
                if not row["samples"]:
                    row["latency_p99_ms"] = None
                result.append(row)
            except (Incompatible, UnsupportedPrecision) as error:
                result.append(
                    dict(
                        seed=seed,
                        samples=0,
                        failures=[str(error)],
                        tail_status="unavailable",
                    )
                )
        return result

    reports = {}
    for case in winner["cases"]:
        windows = []
        for window in sorted(set(cfg.windows_ms) | {t.duration_ms}):
            rows = probe(variant, case, window)
            summary = dict(
                duration_ms=window,
                trajectories=rows,
                estimate=cfg.bootstrap(rows),
                passed=all(not r["failures"] for r in rows),
                tail_supported=all(r["tail_status"] == "estimated" for r in rows),
            )
            summary["evidence"] = (
                "insufficient_seeds"
                if len(rows) < 2
                else "insufficient_samples"
                if not summary["tail_supported"]
                else "estimated"
            )
            if cfg.reference is not None:
                ref = (
                    rows
                    if cfg.reference == variant
                    else probe(cfg.reference, case, window)
                )
                summary.update(reference=cfg.reference, delta=paired(rows, ref, cfg))
            windows.append(summary)
        reports[case] = dict(
            windows=windows,
            stability=[
                dict(
                    seed=seed,
                    status=classify(
                        [w["trajectories"][i] for w in windows], t.max_drift
                    ),
                )
                for i, seed in enumerate(cfg.seeds)
            ],
        )
    return dict(
        frozen=deepcopy(frozen),
        seeds=list(cfg.seeds),
        cases=reports,
        min_tail=cfg.min_tail,
        passed=all(
            w["passed"] for report in reports.values() for w in report["windows"]
        ),
        evaluations=len(cfg.seeds) * len(keys) * len(reports) * len(windows),
    )
