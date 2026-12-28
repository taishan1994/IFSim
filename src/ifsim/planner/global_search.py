"""Small Pareto frontier for jointly constrained theoretical candidates."""


def pareto(rows, metrics=("ttft_ms", "tpot_ms", "cost")):
    out = []
    for row in rows:
        if not any(
            all(float(a.get(m, 0)) <= float(row.get(m, 0)) for m in metrics)
            and any(float(a.get(m, 0)) < float(row.get(m, 0)) for m in metrics)
            for a in rows
            if a is not row
        ):
            out.append(row)
    return out
