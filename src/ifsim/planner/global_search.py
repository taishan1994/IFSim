"""Small Pareto frontier for jointly constrained theoretical candidates."""


def _value(row, metric):
    current = row
    for part in metric.split("."):
        if isinstance(current, dict):
            if part not in current:
                current = None
                break
            current = current.get(part)
        else:
            current = getattr(current, part, None)
        if current is None:
            break
    if current is not None:
        return current
    if isinstance(row, dict):
        pricing = row.get("pricing", {}) or {}
    else:
        pricing = getattr(row, "pricing", {}) or {}
    fine = pricing.get("fine_search", {}) or {}
    if metric in fine:
        return fine.get(metric, 0)
    return 0


def pareto(rows, metrics=("ttft_ms", "tpot_ms", "cost"), maximize=()):
    maximize = set(maximize)

    def better_or_equal(left, right):
        return all(
            float(_value(left, metric)) >= float(_value(right, metric))
            if metric in maximize
            else float(_value(left, metric)) <= float(_value(right, metric))
            for metric in metrics
        )

    def strictly_better(left, right):
        return any(
            float(_value(left, metric)) > float(_value(right, metric))
            if metric in maximize
            else float(_value(left, metric)) < float(_value(right, metric))
            for metric in metrics
        )

    out = []
    for row in rows:
        if not any(
            better_or_equal(a, row)
            and strictly_better(a, row)
            for a in rows
            if a is not row
        ):
            out.append(row)
    return out
