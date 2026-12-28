"""Freeze and validate the analytical participation contract."""


def freeze(report):
    participation = report.get("participation", {})
    models = participation.get("models", {})
    inactive = [name for name, row in models.items() if not row.get("scheduled")]
    fine = report.get("fine_contract", {})
    observed_only = [
        name
        for name, row in models.items()
        if row.get("scheduled") and not row.get("charged")
    ]
    return dict(
        version="2.23.8",
        enabled=len(models),
        inactive=inactive,
        observed_only=observed_only,
        end_to_end=sum(row.get("end_to_end", False) for row in models.values()),
        strict_ready=not inactive,
        pure_theory=True,
        api_compatible=True,
        fine_strict_ready=fine.get("strict_ready", True),
        fine_missing=list(fine.get("missing", ())),
    )
