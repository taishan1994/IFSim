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
    return replace(
        result,
        ttft_ms=ttft,
        tpot_ms=tpot,
        output_tps=rate,
        combined_output_tps=rate,
        extensions=extensions,
    )
