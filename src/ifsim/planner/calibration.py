"""Pure-theory calibration factors for fine Planner charges."""

from math import isfinite


def resolve(config=None):
    config = config or {}
    if not isinstance(config, dict):
        raise ValueError("calibration requires a mapping")
    out = {
        "runtime_factor": config.get("runtime_factor", 1.0),
        "memory_factor": config.get("memory_factor", 1.0),
        "network_factor": config.get("network_factor", 1.0),
        "source": config.get("source", "theoretical_calibration"),
        "confidence": config.get("confidence", 1.0),
    }
    for key in ("runtime_factor", "memory_factor", "network_factor", "confidence"):
        value = out[key]
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(key + " must be finite and positive")
    if not isinstance(out["source"], str) or not out["source"].strip():
        raise ValueError("calibration source must be a nonempty string")
    out["source"] = out["source"].strip()
    return out


def charge(charge, config=None):
    """Scale a planned theoretical charge while preserving its schema."""
    cfg = resolve(config)
    out = dict(charge or {})
    factor = cfg["runtime_factor"]
    for key in ("prefill_ms", "decode_ms", "total_ms"):
        if isinstance(out.get(key), (int, float)):
            out[key] *= factor
    out["calibrated"] = True
    out["calibration"] = cfg
    return out
