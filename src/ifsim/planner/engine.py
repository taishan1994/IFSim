"""Theoretical experiments on top of Planner's per-phase operator ledgers."""

from importlib import import_module


OWNERS = {
    "architecture": "ifsim.model.architecture",
    "multimodal": "ifsim.model.multimodal",
    "graph": "ifsim.execution_engine.graph",
    "lifetime": "ifsim.execution_engine.lifetime",
    "locality": "ifsim.hardware.locality",
    "formats": "ifsim.operators.formats",
    "pipeline": "ifsim.execution_engine.pipeline",
    "network": "ifsim.distributed.network",
    "experts": "ifsim.operators.experts",
    "speculation": "ifsim.model.speculation",
    "output_path": "ifsim.model.output_path",
}
from ..execution_engine.accounting import charge as charge, device as device

FEATURES = tuple(OWNERS)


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
            module = import_module(OWNERS[name])
            result = module.apply(result, model, options, **cfg)
    return result
