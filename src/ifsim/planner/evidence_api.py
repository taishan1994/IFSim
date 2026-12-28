"""One evidence interface shared by all Planner search surfaces."""

from .evidence import missing


def aggregate(reports):
    """Aggregate per-scenario pricing reports without changing old fields."""
    reports = reports or {}
    robust = {
        name: value.get("fine_robust", {})
        for name, value in reports.items()
        if isinstance(value, dict)
    }
    replay = {
        name: value.get("fine_event_replay", {})
        for name, value in reports.items()
        if isinstance(value, dict)
        and value.get("fine_event_replay", {}).get("enabled")
    }
    costs = {
        name: value.get("fine_search", {}).get("cost_per_good_request")
        for name, value in reports.items()
        if isinstance(value, dict)
        and value.get("fine_search", {}).get("cost_per_good_request") is not None
    }
    violations = {
        name: tuple(value.get("violations", ()))
        for name, value in robust.items()
        if value.get("violations")
    }
    required = any(value.get("required") for value in robust.values())
    return {
        "source": "unified_planner_evidence",
        "scenarios": tuple(sorted(reports)),
        "event_replay": bool(replay),
        "event_replay_scenarios": tuple(sorted(replay)),
        "robust_slo": {
            "enabled": bool(robust),
            "required": required,
            "met": not violations if robust else not required,
            "violations": violations,
        },
        "cost": costs,
    }


def aggregate_failures(reports):
    """Return stable scenario-qualified failures for a cross-scenario gate."""
    failures = []
    for name, report in (reports or {}).items():
        robust = (report or {}).get("fine_robust", {})
        if robust.get("required") and not robust.get("enabled"):
            failures.append(f"{name}:fine_robust:unavailable")
        failures.extend(
            f"{name}:fine_robust:{item}" for item in robust.get("violations", ())
        )
    return tuple(sorted(set(failures)))


def normalize(report):
    return dict(
        applied=tuple(report.get("applied", ())),
        missing=tuple(report.get("missing", ())),
        uncovered=tuple(report.get("uncovered", ())),
        evidence=tuple(report.get("evidence", ())),
        participation=report.get("participation", {}),
        attribution=report.get("attribution", {}),
        fine_contract=report.get("fine_contract", {}),
        fine_charge=report.get("fine_charge", {}),
        fine_projection=report.get("fine_projection", {}),
        fine_search=report.get("fine_search", {}),
        fine_sensitivity=report.get("fine_sensitivity", {}),
        fine_robust=report.get("fine_robust", {}),
        fine_event_replay=report.get("fine_event_replay", {}),
        fine_multi_search=report.get("fine_multi_search", {}),
        calibration=report.get("calibration", {}),
        clock_contract=report.get("clock_contract", {}),
        pareto_contract=report.get("pareto_contract", {}),
        robust_failures=report.get("robust_failures", ()),
        cost_basis=report.get("cost_basis", {}),
        allocator=report.get("allocator", {}),
        calibration_uncertainty=report.get("calibration_uncertainty", {}),
        conservation=report.get("conservation", {}),
        regression=report.get("regression", {}),
    )


def require(report, rules=(), *, seeds=()):
    normalized = normalize(report)
    failures = list(missing(report, rules, seeds))
    return dict(
        ok=not failures,
        failures=sorted(set(failures)),
        normalized=normalized,
        source="unified_planner_evidence",
    )
