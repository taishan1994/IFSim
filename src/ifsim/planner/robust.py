"""Finite-window robust bounds for SLO search."""


def bounds(values, confidence=0.95):
    vals = sorted(float(v) for v in values)
    if not vals or not 0 < confidence <= 1:
        raise ValueError("invalid robust sample")
    lo = vals[max(0, int((1 - confidence) * len(vals)) - 1)]
    hi = vals[min(len(vals) - 1, int(confidence * len(vals)))]
    return dict(
        min=vals[0],
        mean=sum(vals) / len(vals),
        max=vals[-1],
        lower=lo,
        upper=hi,
        confidence=confidence,
        samples=len(vals),
        source="finite_theoretical_bound",
    )
