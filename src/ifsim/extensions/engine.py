"""Theoretical experiments on top of Planner's per-phase operator ledgers."""

from dataclasses import replace
from importlib import import_module
from math import isfinite

from ..config import DEVICES

FEATURES = (
    "architecture",
    "multimodal",
    "graph",
    "lifetime",
    "locality",
    "formats",
    "pipeline",
    "network",
    "experts",
    "speculation",
    "output_path",
)


def validate(experiment):
    # Prevent different paths from replacing the same baseline work twice.
    claimed = set()
    for name, cfg in experiment.items():
        if not isinstance(cfg, dict):
            raise TypeError("experiment details require mappings")
        owners = []
        if name == "graph":
            owners = [
                (phase, node["operator"])
                for phase, rows in cfg.items()
                for node in (rows or [])
                if "operator" in node
            ]
        if name in ("network", "locality"):
            owners = [
                (cfg.get("phase", "prefill"), op) for op in cfg.get("replace_ops", ())
            ]
        if name == "experts":
            owners = [
                (cfg.get("phase", "prefill"), op)
                for op in ("gate_up", "silu_mul", "down", "dispatch", "combine")
            ]
        if claimed.intersection(owners):
            raise ValueError("phase operator replaced twice")
        claimed.update(owners)
    if set(experiment) == {"pipeline", "speculation"}:
        if set(experiment["pipeline"]) != {"batches"}:
            raise ValueError("combined verification uses model-derived stage durations")
        return
    if "pipeline" in experiment and len(experiment) > 1:
        raise ValueError("pipeline uses its own stage clock")
    if "speculation" in experiment and len(experiment) > 1:
        raise ValueError("speculation uses its own token clock")
    if experiment.get("architecture", {}).get("layers") is not None and claimed:
        raise ValueError("custom layer prices cannot also replace baseline operators")


def run(result, model, options, experiment):
    if not isinstance(experiment, dict) or set(experiment) - set(FEATURES):
        raise ValueError("unknown experiment")
    validate(experiment)
    if (
        set(experiment) == {"speculation"}
        and "request_paths" in experiment["speculation"]
    ):
        experiment = dict(experiment, pipeline={"batches": [result.plan.batch]})
    if set(experiment) == {"pipeline", "speculation"}:
        from ifsim.model.speculation import combined

        return combined(result, model, options, **experiment)
    for name in FEATURES:
        if name in experiment:
            cfg = experiment[name]
            if not isinstance(cfg, dict):
                raise TypeError("experiment details require mappings")
            module = import_module("." + name, __package__)
            result = module.apply(result, model, options, **cfg)
    return result


def device(opts):
    return opts.get("device", DEVICES["h100"])


def charge(r, o, name, report, pre=0.0, dec=0.0, extra=0.0, throughput=None):
    n = o.get("output", 128) - 1
    t = r.ttft_ms + pre
    d = (r.tpot_ms or 0) + dec if n else 0.0
    if name == "output_path" and abs(d) < 1e-14:
        d = 0.0
    if (
        not isfinite(t + d + extra)
        or t <= 0
        or d < 0
        or (n and not d and name != "output_path")
        or extra < 0
    ):
        raise ValueError("invalid aggregate time or allocation")
    stages = tuple(replace(s, activation=s.activation + extra) for s in r.stages)
    rate = (
        throughput
        if throughput is not None
        else 1000 * r.plan.requests * (n + 1) / (t + n * d)
    )
    report.update(
        prefill_delta_ms=pre,
        decode_delta_ms=dec if n else 0,
        extra_bytes_per_stage=extra,
    )
    return replace(
        r,
        ttft_ms=t,
        tpot_ms=d if n else None,
        output_tps=rate,
        combined_output_tps=rate
        * (1 + r.background_tokens / (r.plan.requests * (n + 1))),
        prefill_ms={**r.prefill_ms, name: pre},
        decode_ms={**r.decode_ms, name: dec} if n else r.decode_ms,
        decode_intervals=tuple(x + dec for x in r.decode_intervals),
        stages=stages,
        fits=r.fits and all(s.total <= device(o).gib * 2**30 for s in stages),
        extensions={**r.extensions, name: report},
    )
