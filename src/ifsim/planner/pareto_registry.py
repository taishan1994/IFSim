"""Canonical metric directions shared by Planner Pareto paths."""

METRICS = {
    "good_qps": "max",
    "output_tps": "max",
    "latency_p99_ms": "min",
    "ttft_ms": "min",
    "tpot_ms": "min",
    "cost_per_good": "min",
    "cost_per_good_request": "min",
    "peak_bytes": "min",
}


def resolve(metrics):
    names = tuple(metrics or ("good_qps", "latency_p99_ms", "cost_per_good"))
    if not names or any(name not in METRICS for name in names):
        raise ValueError("unknown Pareto metric")
    return tuple((name, METRICS[name]) for name in names)
