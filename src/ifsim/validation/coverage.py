"""Coverage and confidence summary."""


def summarize(participation):
    models = participation.get("models", {})
    total = len(models)
    return dict(
        enabled=total,
        scheduled=sum(x["scheduled"] for x in models.values()),
        charged=sum(x["charged"] for x in models.values()),
        end_to_end=sum(x["end_to_end"] for x in models.values()),
        ratios={
            k: (sum(x[k] for x in models.values()) / total if total else 0.0)
            for k in ("scheduled", "charged", "end_to_end")
        },
        source="theoretical_coverage",
    )
