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
        "fragmentation_factor": config.get("fragmentation_factor", 1.0),
    }
    for key in ("runtime_factor", "memory_factor", "network_factor", "confidence", "fragmentation_factor"):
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


def _network_work(result):
    values = []
    execution = getattr(result, "execution", None) or {}
    metrics = getattr(result, "metrics", None) or {}
    for source in (execution, metrics, getattr(result, "extensions", {}) or {}):
        if isinstance(source, dict):
            value = source.get("network_ms", 0)
            if isinstance(value, (int, float)):
                values.append(value)
    return max(values, default=0.0)


def apply_result(result, config=None, options=None):
    """Apply memory and network calibration to a theoretical result."""
    from dataclasses import replace

    cfg = resolve(config)
    options = options or {}
    memory_factor = cfg["memory_factor"] * cfg["fragmentation_factor"]
    network_factor = cfg["network_factor"]
    peak = getattr(result, "peak", None)
    peak_bytes = getattr(peak, "total", None)
    updates = {}
    if isinstance(peak_bytes, (int, float)):
        calibrated_peak = peak_bytes * memory_factor
        device = options.get("device")
        limit = getattr(device, "gib", 0) * 2**30 if device is not None else 0
        if limit:
            updates["fits"] = bool(getattr(result, "fits", True) and calibrated_peak <= limit)
        ext = dict(getattr(result, "extensions", {}) or {})
        ext["calibrated_peak_bytes"] = calibrated_peak
        ext["calibration_memory_factor"] = memory_factor
        updates["extensions"] = ext
    network_ms = _network_work(result)
    if network_ms and network_factor != 1:
        delta = network_ms * (network_factor - 1)
        if hasattr(result, "ttft_ms"):
            updates["ttft_ms"] = result.ttft_ms + delta
            if result.tpot_ms is not None:
                updates["tpot_ms"] = result.tpot_ms + delta
            output = max(0, int(options.get("output", 128)) - 1)
            updates["output_tps"] = 1000 * getattr(getattr(result, "plan", None), "requests", 1) * (output + 1) / max(
                updates["ttft_ms"] + output * (updates.get("tpot_ms", result.tpot_ms) or 0), 1e-12
            )
    return replace(result, **updates) if updates else result


def uncertainty(config=None):
    cfg = resolve(config)
    spread = max(0.0, 1.0 - cfg["confidence"])
    return {
        "confidence": cfg["confidence"],
        "runtime_factor": [cfg["runtime_factor"] * (1 - spread), cfg["runtime_factor"] * (1 + spread)],
        "memory_factor": [cfg["memory_factor"] * (1 - spread), cfg["memory_factor"] * (1 + spread)],
        "network_factor": [cfg["network_factor"] * (1 - spread), cfg["network_factor"] * (1 + spread)],
        "source": "finite_theoretical_calibration_interval",
    }
