"""Opt-in phase-aware charging of selected fine theoretical effects."""

from dataclasses import is_dataclass, replace


def plan(effects, config=None):
    config = config or {}
    if not isinstance(config, dict):
        raise ValueError("fine_charge requires a mapping")
    selected = config.get("models", ())
    if isinstance(selected, dict):
        selected = tuple(selected)
    if not isinstance(selected, (tuple, list, set)):
        raise ValueError("fine_charge.models requires model names")
    names = tuple(dict.fromkeys(str(x) for x in selected))
    scale = config.get("scale", 1.0)
    if type(scale) not in (int, float) or scale < 0:
        raise ValueError("fine_charge.scale must be nonnegative")
    phase = config.get("phase", "split")
    if phase not in ("prefill", "decode", "split"):
        raise ValueError("fine_charge.phase must be prefill, decode or split")
    fraction = config.get("prefill_fraction", 0.5)
    if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
        raise ValueError("fine_charge.prefill_fraction must be in [0, 1]")
    rows = (effects or {}).get("models", {})
    charges = []
    for name in names:
        row = rows.get(name)
        if row is None:
            continue
        timing = max(0.0, float(row.get("timing_ms", 0))) * scale
        charges.append(dict(model=name, timing_ms=timing, source=row.get("source")))
    total = sum(x["timing_ms"] for x in charges)
    if phase == "prefill":
        prefill, decode = total, 0.0
    elif phase == "decode":
        prefill, decode = 0.0, total
    else:
        prefill, decode = total * fraction, total * (1 - fraction)
    return dict(
        enabled=bool(config.get("apply", False)),
        models=charges,
        selected=names,
        total_ms=total,
        prefill_ms=prefill,
        decode_ms=decode,
        phase=phase,
        source="opt_in_theoretical_fine_charge",
    )


def apply(result, options, charge):
    """Apply a planned charge to a Prediction while preserving old fields."""
    if not charge.get("enabled") or not is_dataclass(result):
        return result
    if not hasattr(result, "ttft_ms") or not hasattr(result, "tpot_ms"):
        return result
    output = max(0, int(options.get("output", 128)) - 1)
    ttft = result.ttft_ms + charge["prefill_ms"]
    tpot = (result.tpot_ms or 0.0) + charge["decode_ms"] if output else None
    requests = getattr(getattr(result, "plan", None), "requests", 1) or 1
    rate = 1000 * requests * (output + 1) / (ttft + output * (tpot or 0.0))
    extensions = dict(getattr(result, "extensions", {}) or {})
    extensions["fine_charge"] = charge
    updates = dict(
        ttft_ms=ttft,
        tpot_ms=tpot,
        output_tps=rate,
        combined_output_tps=rate,
        extensions=extensions,
    )
    if hasattr(result, "elapsed_ms") and isinstance(result.elapsed_ms, (int, float)):
        updates["elapsed_ms"] = result.elapsed_ms + charge["prefill_ms"] + output * charge["decode_ms"]
    return replace(result, **updates)


def _shift(value, delta):
    if isinstance(value, dict):
        return {
            key: (
                item + delta
                if key in {"mean", "max", "p50", "p95", "p99", "min"}
                and isinstance(item, (int, float))
                else item
            )
            for key, item in value.items()
        }
    return value + delta if isinstance(value, (int, float)) else value


def apply_metrics(result, options, charge):
    """Apply a charge to route results that expose only a metrics mapping."""
    if not charge.get("enabled") or not is_dataclass(result) or hasattr(result, "ttft_ms"):
        return result
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return result
    output = max(0, int(options.get("output", 128)) - 1)
    updated = dict(metrics)
    if "ttft_ms" in updated:
        updated["ttft_ms"] = _shift(updated["ttft_ms"], charge["prefill_ms"])
    if "tpot_ms" in updated:
        updated["tpot_ms"] = _shift(updated["tpot_ms"], charge["decode_ms"])
    elapsed = updated.get("elapsed_ms")
    if isinstance(elapsed, (int, float)):
        delta = charge["prefill_ms"] + output * charge["decode_ms"]
        old = max(elapsed, 1e-12)
        updated["elapsed_ms"] = elapsed + delta
        for key in ("output_tps", "goodput_tps", "task_goodput_tps"):
            if isinstance(updated.get(key), (int, float)):
                updated[key] *= old / updated["elapsed_ms"]
    updated["fine_charge"] = charge
    return replace(result, metrics=updated)
