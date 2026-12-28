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
    )


def require(report, rules=(), *, seeds=()):
    normalized = normalize(report)
    failures = list(normalized["missing"])
    failures.extend(missing(report, rules, seeds))
    return dict(
        ok=not failures,
        failures=sorted(set(failures)),
        normalized=normalized,
        source="unified_planner_evidence",
    )
