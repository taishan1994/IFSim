"""Compact cross-path regression evidence for theoretical Planner results."""


def summarize(result):
    metrics = getattr(result, "metrics", {}) or {}
    return {
        "path": "traffic" if getattr(result, "traffic", None) is not None else "static",
        "fits": bool(getattr(result, "fits", True)),
        "ttft_ms": getattr(result, "ttft_ms", metrics.get("ttft_ms")),
        "tpot_ms": getattr(result, "tpot_ms", metrics.get("tpot_ms")),
        "peak_bytes": getattr(getattr(result, "peak", None), "total", metrics.get("peak_bytes")),
        "source": "theoretical_regression_matrix",
    }
