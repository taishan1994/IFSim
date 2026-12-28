"""Participation ledger for fine-grained analytical models.

The registry is deliberately additive. It never changes legacy metrics or timing.
It explains whether an enabled section reached a scheduled kernel, produced
charged evidence, and had a measurable path into the end-to-end result.
"""

from collections import Counter

SECTIONS = (
    "host",
    "arena",
    "network",
    "events",
    "buffering",
    "transactions",
    "fusion",
    "tensors",
    "ledger",
    "operators",
    "access",
    "routing",
    "timeline",
    "inputs",
    "snapshots",
    "control",
    "elastic",
    "prefix",
    "speculation",
    "paths",
    "pipeline",
    "graph",
    "formats",
    "locality",
    "vision",
    "lora",
    "experts",
    "architecture",
)


def _configured(value):
    return value is not None and value is not False


def build(policy, report, result, options, audit=None):
    """Return a stable participation report without altering the result."""
    if policy is None:
        return {"version": 1, "mode": "legacy", "models": {}, "summary": {}}
    cfg = policy.describe()
    applied = set(report.get("applied", ()))
    evidence = report.get("evidence", ())
    counts = Counter(row.get("capability") for row in evidence if row.get("capability"))
    charged = Counter(row.get("capability") for row in evidence if row.get("charged"))
    timeline = bool(getattr(result, "timeline", None))
    execution = getattr(result, "execution", None) or {}
    metrics = getattr(result, "metrics", None) or getattr(result, "extensions", {})
    timing = any(
        metrics.get(k) is not None or getattr(result, k, None) is not None
        for k in ("ttft_ms", "tpot_ms", "elapsed_ms", "output_tps")
    )
    models = {}
    auto_sections = {
        "arena",
        "network",
        "events",
        "buffering",
        "transactions",
        "fusion",
        "elastic",
    }
    for name in SECTIONS:
        value = cfg.get(name)
        if not _configured(value):
            continue
        if name in auto_sections and name not in applied and counts[name] == 0:
            continue
        observed = counts[name] > 0 or name in applied
        charged_count = charged[name]
        scheduled = name in applied or observed
        end_to_end = bool(
            scheduled
            and timing
            and (
                timeline
                or execution.get("integrated_trace")
                or metrics.get("dynamic_events")
                or name
                in {
                    "operators",
                    "buffering",
                    "fusion",
                    "transactions",
                    "access",
                    "host",
                }
            )
        )
        reason = []
        if not scheduled:
            reason.append("enabled_without_work")
        elif not charged_count and name not in {"timeline", "control", "elastic"}:
            reason.append("observed_or_structural_only")
        if report.get("uncovered") and name in " ".join(report["uncovered"]):
            reason.append("uncovered_resource")
        models[name] = dict(
            enabled=True,
            scheduled=scheduled,
            applied=name in applied,
            observed=counts[name] > 0,
            charged=charged_count > 0,
            evidence=counts[name],
            charged_evidence=charged_count,
            end_to_end=end_to_end,
            impact=(
                "timing_or_capacity"
                if end_to_end
                else "memory_or_structure"
                if scheduled
                else "none"
            ),
            reason=reason,
        )
    summary = Counter()
    for row in models.values():
        summary["enabled"] += 1
        summary["scheduled"] += row["scheduled"]
        summary["charged"] += row["charged"]
        summary["end_to_end"] += row["end_to_end"]
    return {
        "version": 1,
        "mode": "integrated",
        "models": models,
        "summary": dict(summary),
        "uncovered": list(report.get("uncovered", ())),
    }
