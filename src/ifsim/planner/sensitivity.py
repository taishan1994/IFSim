"""Numerical A/B sensitivity for analytical predictions."""

FIELDS = ("ttft_ms", "tpot_ms", "output_tps", "elapsed_ms", "peak_bytes", "peak_gib")


def _value(result, name):
    value = getattr(result, name, None)
    if value is None:
        metrics = getattr(result, "metrics", {}) or getattr(result, "extensions", {})
        value = metrics.get(name)
    return value


def compare(reference, variant, fields=FIELDS, *, abs_tol=1e-12, rel_tol=1e-9):
    rows = {}
    changed = []
    for name in fields:
        before = _value(reference, name)
        after = _value(variant, name)
        if before is None and after is None:
            continue
        delta = None if before is None or after is None else after - before
        active = (
            before is None
            or after is None
            or abs(delta)
            > max(abs_tol, rel_tol * max(abs(before or 0), abs(after or 0), 1))
        )
        rows[name] = dict(before=before, after=after, delta=delta, changed=active)
        if active:
            changed.append(name)
    return dict(
        changed=changed,
        fields=rows,
        sensitive=bool(changed),
        source="numerical_ab",
        absolute_tolerance=abs_tol,
        relative_tolerance=rel_tol,
    )


def annotate(result, reference, report=None):
    data = compare(reference, result)
    if report is None:
        report = getattr(result, "pricing", None)
    if report is not None:
        report["sensitivity"] = data
    return data
