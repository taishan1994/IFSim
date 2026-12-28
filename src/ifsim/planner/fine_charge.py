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


def _shift_request(row, charge, options):
    if not isinstance(row, dict):
        return row
    out = dict(row)
    prefill = charge.get("prefill_ms", 0.0)
    decode = charge.get("decode_ms", 0.0)
    tokens = list(out.get("token_ms", ()))
    if tokens:
        out["token_ms"] = [
            value + prefill + index * decode
            for index, value in enumerate(tokens)
        ]
        count = len(tokens)
        out["ttft_ms"] = out.get("ttft_ms", 0.0) + prefill
        if count > 1:
            out["tpot_ms"] = out.get("tpot_ms", 0.0) + decode
        out["latency_ms"] = out.get("latency_ms", 0.0) + prefill + (count - 1) * decode
        for key in ("completion_ms", "end_ms"):
            if isinstance(out.get(key), (int, float)):
                out[key] += prefill + (count - 1) * decode
    ttft_limit = options.get("target_ttft_ms")
    tpot_limit = options.get("target_tpot_ms")
    if out.get("met") and (
        ttft_limit is not None and out.get("ttft_ms", 0) > ttft_limit
        or tpot_limit is not None
        and out.get("tpot_ms") is not None
        and out["tpot_ms"] > tpot_limit
    ):
        out["met"] = False
    return out


def apply_metrics(result, options, charge):
    """Apply a charge to route results that expose only a metrics mapping."""
    if not charge.get("enabled") or not is_dataclass(result) or hasattr(result, "ttft_ms"):
        return result
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return result
    output = max(0, int(options.get("output", 128)) - 1)
    updated = dict(metrics)
    requests = getattr(result, "requests", None)
    updated_requests = (
        [_shift_request(row, charge, options) for row in requests]
        if isinstance(requests, list)
        else requests
    )
    if "ttft_ms" in updated:
        updated["ttft_ms"] = _shift(updated["ttft_ms"], charge["prefill_ms"])
    if "tpot_ms" in updated:
        updated["tpot_ms"] = _shift(updated["tpot_ms"], charge["decode_ms"])
    total_delta = charge["prefill_ms"] + output * charge["decode_ms"]
    if "latency_ms" in updated:
        updated["latency_ms"] = _shift(updated["latency_ms"], total_delta)
    if "max_gap_ms" in updated:
        updated["max_gap_ms"] = _shift(updated["max_gap_ms"], charge["decode_ms"])
    elapsed = updated.get("elapsed_ms")
    if isinstance(elapsed, (int, float)):
        delta = total_delta
        old = max(elapsed, 1e-12)
        updated["elapsed_ms"] = elapsed + delta
        for key in ("output_tps", "goodput_tps", "task_goodput_tps"):
            if isinstance(updated.get(key), (int, float)):
                updated[key] *= old / updated["elapsed_ms"]
    updated["fine_charge"] = charge
    if isinstance(updated.get("runs"), list) and updated_requests:
        runs = []
        traffic = getattr(result, "traffic", None)
        for run in updated["runs"]:
            item = dict(run)
            cohort = [
                row
                for row in updated_requests
                if row.get("seed") == item.get("seed")
                and (
                    traffic is None
                    or traffic.warmup_ms <= row.get("arrival_ms", 0) < traffic.horizon
                )
            ]
            if cohort and "good" in item:
                item["good"] = sum(bool(row.get("met")) for row in cohort)
                if "latency_ms" in item:
                    item["latency_ms"] = _shift(item["latency_ms"], total_delta)
                if "ttft_ms" in item:
                    item["ttft_ms"] = _shift(item["ttft_ms"], charge["prefill_ms"])
                if "tpot_ms" in item:
                    item["tpot_ms"] = _shift(item["tpot_ms"], charge["decode_ms"])
                if traffic is not None:
                    item["good_qps"] = item["good"] / (traffic.duration_ms / 1000)
                    item["success_rate"] = item["good"] / len(cohort)
                if item["good"] and isinstance(item.get("cost"), (int, float)):
                    item["cost_per_good_request"] = item["cost"] / item["good"]
            runs.append(item)
        updated["runs"] = runs
        costs = [
            row["cost_per_good_request"]
            for row in runs
            if isinstance(row.get("cost_per_good_request"), (int, float))
        ]
        if costs:
            updated["cost_per_good_request"] = max(costs)
    fields = {"metrics": updated}
    if isinstance(requests, list):
        fields["requests"] = updated_requests
    return replace(result, **fields)
