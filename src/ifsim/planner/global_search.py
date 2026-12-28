"""Small Pareto frontier for jointly constrained theoretical candidates."""


def _value(row, metric):
    if metric in row:
        return row.get(metric, 0)
    fine = (row.get("pricing", {}) or {}).get("fine_search", {})
    if metric in fine:
        return fine.get(metric, 0)
    return 0


def pareto(rows, metrics=("ttft_ms", "tpot_ms", "cost")):
    out = []
    for row in rows:
        if not any(
            all(float(_value(a, m)) <= float(_value(row, m)) for m in metrics)
            and any(float(_value(a, m)) < float(_value(row, m)) for m in metrics)
            for a in rows
            if a is not row
        ):
            out.append(row)
    return out
