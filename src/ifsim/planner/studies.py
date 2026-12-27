"""Optional, composable analytical reports for Planner candidates."""

from importlib import import_module
from ifsim.serving.router import route

STUDIES = {
    "tensors": "operators.tensors",
    "fusion": "operators.fusion",
    "transactions": "hardware.transactions",
    "buffering": "hardware.buffering",
    "branches": "model.branches",
    "events": "execution_engine.events",
    "arena": "execution_engine.arena",
    "collective": "distributed.rounds",
    "mesh": "distributed.mesh",
    "stream": "serving.open_stream",
    "host": "serving.host",
    "capabilities": "planner.studies",
}


def attach(result, model, options, theory):
    if not isinstance(theory, dict) or set(theory) - STUDIES.keys():
        raise ValueError(f"expected theory mapping with keys {list(STUDIES)}")
    reports = {}
    for key, module in STUDIES.items():
        if key in theory:
            if not isinstance(theory[key], dict):
                raise ValueError(f"expected mapping for {key}")
            fn = getattr(import_module("ifsim." + module), key)
            reports[key] = fn(result, model, options, reports, **theory[key])
    dest = result.extensions if hasattr(result, "extensions") else result.metrics
    dest["theory"] = reports
    return result


def capabilities(result, model, options, reports, *, cases):
    """Probe real prediction paths. Each case supplies a complete workload."""
    from .evaluate import predict

    rows = []
    for name, case in cases.items():
        if "theory" in case:
            raise ValueError("nested capability probes")
        config = dict(case)
        plan = config.pop("plan", result.plan)
        try:
            x = predict(model, plan, **config)
            status = "supported" if getattr(x, "fits", True) else "capacity"
            reason = None if status == "supported" else "memory"
        except (ValueError, TypeError) as exc:
            status = "rejected"
            reason = str(exc)
        rows.append(dict(name=name, mode=route(config), status=status, reason=reason))
    return rows
