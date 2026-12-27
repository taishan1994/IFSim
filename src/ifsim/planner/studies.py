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
    "interactions": "validation.verification",
    "verification": "validation.verification",
}


def attach(result, model, options, theory):
    if not isinstance(theory, dict) or set(theory) - STUDIES.keys():
        raise ValueError(f"expected theory mapping with keys {list(STUDIES)}")
    from inspect import signature
    from .evaluate import predict

    accepted = signature(predict).parameters
    options = {
        k: v
        for k, v in options.items()
        if k not in ("model", "plan")
        and (
            k in accepted
            or k in ("pp_depths", "experiment", "token_slo", "review_decode")
        )
    }
    if hasattr(result, "traffic"):
        options["traffic"] = result.traffic
    if getattr(result, "prefill_chunk_size", None):
        options["prefill_chunk_size"] = result.prefill_chunk_size
    reports = {}
    for key, module in STUDIES.items():
        if key in theory:
            if not isinstance(theory[key], dict):
                raise ValueError(f"expected mapping for {key}")
            fn = getattr(import_module("ifsim." + module), key)
            try:
                reports[key] = fn(result, model, options, reports, **theory[key])
            except KeyError as exc:
                raise ValueError(
                    f"{key} needs a valid field, reference or prerequisite: {exc}"
                ) from exc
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
