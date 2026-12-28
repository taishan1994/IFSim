"""Causal attribution from committed evidence to visible metrics."""

from collections import defaultdict


def build(result, pricing):
    evidence = pricing.get("evidence", ())
    by = defaultdict(float)
    counts = defaultdict(int)
    for row in evidence:
        name = row.get("capability", "unknown")
        work = row.get("work", 0)
        if isinstance(work, (int, float)):
            by[name] += work
        counts[name] += 1
    clock = pricing.get("clock_trace", {})
    spans = clock.get("spans", ())
    critical = sorted(spans, key=lambda x: x.get("end_ms", 0), reverse=True)[:8]
    metrics = getattr(result, "metrics", None) or getattr(result, "extensions", {})
    visible = {
        k: metrics.get(k)
        for k in ("ttft_ms", "tpot_ms", "output_tps", "elapsed_ms")
        if k in metrics
    }
    return dict(
        metrics=visible,
        evidence_work=dict(by),
        evidence_count=dict(counts),
        critical_spans=critical,
        causal_contract=dict(
            timing=bool(clock.get("critical_ms", 0) or by),
            capacity=bool(metrics.get("peak_bytes") or metrics.get("peak_replicas")),
            queue=bool(metrics.get("queue_ms") or metrics.get("backlog")),
        ),
    )
