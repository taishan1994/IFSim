"""Map fine theoretical effects to the committed resource ledger."""


def build(fine_effects, resource_arbitration=None):
    resources = dict((resource_arbitration or {}).get("resources", {}))
    reserved = dict((resource_arbitration or {}).get("reserved_work_ms", {}))
    total = sum(float(value) for value in resources.values())
    rows = {}
    for name, model in (fine_effects or {}).get("models", {}).items():
        timing = float(model.get("timing_ms", 0) or 0)
        share = timing / total if total and timing > 0 else 0.0
        rows[name] = dict(
            model=name,
            resource_share=share,
            resource_ms=timing * share,
            reservations_ms=share * sum(float(x) for x in reserved.values()),
            capacity_evidence=bool(resources or reserved),
            source="committed_resource_ledger",
        )
    allocated = sum(x["resource_ms"] for x in rows.values())
    unattributed = max(0.0, total - allocated)
    return dict(
        resources=resources,
        reserved_work_ms=reserved,
        total_resource_ms=total,
        models=rows,
        unattributed_resource_ms=unattributed,
        conservation_error=total - allocated - unattributed,
        source="theoretical_fine_resource_effects",
    )
