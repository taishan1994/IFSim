"""Normalize fine theoretical models into one Planner effect ledger.

The ledger is additive. It records the selected theoretical result and the
evidence available to the end-to-end report without replacing legacy metrics.
"""


def _selected(payload):
    if not isinstance(payload, dict):
        return None
    rows = payload.get("candidates")
    if isinstance(rows, (list, tuple)) and rows:
        return rows[0]
    if payload.get("events"):
        return payload["events"][0]
    return None


def _timing(payload):
    if not isinstance(payload, dict):
        return 0.0
    for key in ("total_ms", "tool_ms", "overhead_ms", "critical_ms"):
        value = payload.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    rows = payload.get("candidates")
    if isinstance(rows, (list, tuple)) and rows:
        value = rows[0].get("score") if isinstance(rows[0], dict) else rows[0]
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return 0.0


def build(models, report=None):
    """Return a stable selected-effect ledger for fine theoretical models."""
    report = report or {}
    rows = {}
    total_ms = 0.0
    for name, payload in (models or {}).items():
        if name in {"kernel_attribution", "resource_effects"}:
            continue
        if not isinstance(payload, dict):
            continue
        selected = _selected(payload)
        timing_ms = _timing(payload)
        source = payload.get("source", "theoretical_fine_model")
        row = dict(
            model=name,
            enabled=True,
            scheduled=bool(payload.get("events") or payload.get("candidates") or payload),
            selected=selected,
            timing_ms=timing_ms,
            source=source,
            charged=False,
            end_to_end=False,
        )
        # A model is charged only when the existing report exposes committed
        # timing or resource evidence. Candidate-only searches stay auditable
        # without being mistaken for runtime measurements.
        if name == "graph":
            row["charged"] = bool(payload.get("events")) and bool(
                report.get("resource_arbitration")
                or report.get("clock_trace")
            )
        elif name in {"fusion", "fusion_global", "tiles", "preemption"}:
            row["charged"] = bool(report.get("clock_trace"))
        elif name in {"cache", "agent", "parallel", "lowering"}:
            row["charged"] = bool(report.get("evidence")) or bool(
                report.get("clock_trace")
            )
        row["end_to_end"] = row["charged"] and timing_ms >= 0
        rows[name] = row
        if row["end_to_end"]:
            total_ms += timing_ms
    return dict(
        version=1,
        models=rows,
        selected={name: row["selected"] for name, row in rows.items()},
        theoretical_ms=total_ms,
        charged=sum(row["charged"] for row in rows.values()),
        end_to_end=sum(row["end_to_end"] for row in rows.values()),
        source="unified_fine_effect_ledger",
    )
