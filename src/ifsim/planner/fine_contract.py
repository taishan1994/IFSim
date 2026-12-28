"""Evidence contract for fine theoretical models."""


def build(models, effects):
    rows = {}
    missing = []
    for name, payload in (models or {}).items():
        if name in {"kernel_attribution", "resource_effects"}:
            continue
        effect = (effects or {}).get("models", {}).get(name, {})
        unresolved = int(payload.get("unresolved", 0)) if isinstance(payload, dict) else 0
        row = dict(
            model=name,
            scheduled=bool(payload),
            charged=bool(effect.get("charged")),
            end_to_end=bool(effect.get("end_to_end")),
            unresolved=unresolved,
            pure_theory=True,
        )
        if unresolved:
            missing.append(name + "@resolved")
        if row["scheduled"] and not row["end_to_end"]:
            missing.append(name + "@end_to_end")
        rows[name] = row
    return dict(
        version=1,
        models=rows,
        missing=sorted(set(missing)),
        strict_ready=not missing,
        pure_theory=True,
        source="unified_fine_evidence_contract",
    )
