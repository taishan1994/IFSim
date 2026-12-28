"""Explicit denominator and window metadata for theoretical cost results."""


def describe(result, scope="pooled"):
    traffic = getattr(result, "traffic", None)
    return {
        "metric": "cost_per_good_request" if traffic else "cost_per_good",
        "scope": scope,
        "window": "arrival_window" if traffic else "phase_end",
        "drain_included": bool(traffic),
        "denominator": "good_requests" if traffic else "good_samples",
        "seeds": tuple(getattr(traffic, "seeds", ())) if traffic else (),
        "source": "theoretical_billing_contract",
    }
