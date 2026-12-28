"""One evidence interface shared by all Planner search surfaces."""

from .evidence import missing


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
