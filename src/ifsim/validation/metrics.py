"""Per-token service-level accounting."""

import itertools
from ifsim.serving.continuous import distribution
from ifsim.hardware.core import positive


def token_metrics(rows, slo):
    limits = {"mean_tpot_ms", "max_itl_ms", "p99_itl_ms", "mean_ttft_ms"}
    if set(slo) - limits:
        raise ValueError("unknown token SLO")
    positive(**slo)
    gaps = []
    means = []
    first = []
    ttft = []
    for row in rows:
        if "token_ms" not in row:
            continue
        times = row['token_ms']
        if not times:
            continue
        ttft.append(row["ttft_ms"])
        if len(times) > 1:
            g = [b - a for a, b in itertools.pairwise(times)]
            gaps.extend(g)
            first.append(g[0])
            means.append(sum(g) / len(g))

    def avg(xs):
        return sum(xs) / len(xs) if xs else None

    itl = distribution(gaps)
    values = {
        "mean_tpot_ms": avg(means),
        "max_itl_ms": max(gaps, default=None),
        "p99_itl_ms": itl["p99"] if itl else None,
        "mean_ttft_ms": avg(ttft),
    }
    return dict(
        **values,
        itl_ms=itl,
        token_weighted_ms=avg(gaps),
        first_gap_ms=distribution(first),
        requests=len(ttft),
        tpot_requests=len(means),
        denominators=dict(ttft=len(ttft), tpot=len(means), itl=len(gaps)),
        status={k:("skipped" if v is None else "failed" if k in slo and v>slo[k]+1e-9 else "checked") for k,v in values.items()},
        intervals=len(gaps),
        met=all(values[k] is None or values[k] <= v + 1e-9 for k, v in slo.items()),
    )
