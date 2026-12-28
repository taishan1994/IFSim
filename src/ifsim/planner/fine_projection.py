"""SLO projection for opt-in fine theoretical charges."""


def project(result, charge, options, baseline=None, already_applied=False):
    """Project SLO values without recharging an event-level replay.

    ``already_applied`` is internal plumbing for traffic replay.  In that mode
    the event clock already contains the theoretical fine overhead, so the
    observed result is the projected result and the incremental delta is zero.
    """
    baseline = baseline or {}
    if not hasattr(result, "ttft_ms") or not hasattr(result, "tpot_ms"):
        metrics = getattr(result, "metrics", None)
        if isinstance(metrics, dict) and isinstance(metrics.get("ttft_ms"), dict):
            ttft = metrics["ttft_ms"].get("mean", metrics["ttft_ms"].get("max"))
            tpot_row = metrics.get("tpot_ms") or {}
            tpot = tpot_row.get("mean", tpot_row.get("max")) if isinstance(tpot_row, dict) else tpot_row
            if isinstance(ttft, (int, float)):
                pre = float(charge.get("prefill_ms", 0))
                dec = float(charge.get("decode_ms", 0))
                projected_ttft = ttft if already_applied else ttft + pre
                projected_tpot = tpot if already_applied else (tpot or 0) + dec
                return dict(
                    enabled=bool(charge.get("enabled")),
                    supported=True,
                    baseline=dict(ttft_ms=ttft, tpot_ms=tpot),
                    projected=dict(ttft_ms=projected_ttft, tpot_ms=projected_tpot),
                    delta=dict(
                        ttft_ms=0.0 if already_applied else pre,
                        tpot_ms=0.0 if already_applied else dec,
                    ),
                    slo=dict(ttft=True, tpot=True),
                    source="theoretical_fine_slo_projection",
                )
        return dict(
            enabled=bool(charge.get("enabled")),
            supported=False,
            baseline={},
            projected={},
            delta={},
            slo={"ttft": None, "tpot": None},
            source="theoretical_fine_slo_projection",
        )
    output = max(0, int(options.get("output", 128)) - 1)
    base_ttft = float(baseline["ttft_ms"] if "ttft_ms" in baseline else result.ttft_ms)
    base_tpot = baseline["tpot_ms"] if "tpot_ms" in baseline else result.tpot_ms
    if already_applied:
        base_ttft = float(result.ttft_ms)
        base_tpot = result.tpot_ms
    projected_tpot = result.tpot_ms
    elapsed = result.ttft_ms + output * (projected_tpot or 0.0)
    target_ttft = options.get("target_ttft_ms")
    target_tpot = options.get("target_tpot_ms")
    return dict(
        enabled=bool(charge.get("enabled")),
        supported=True,
        baseline=dict(ttft_ms=base_ttft, tpot_ms=base_tpot),
        projected=dict(
            ttft_ms=result.ttft_ms,
            tpot_ms=projected_tpot,
            output_tps=result.output_tps,
            elapsed_ms=elapsed,
        ),
        delta=dict(
            ttft_ms=0.0 if already_applied else result.ttft_ms - base_ttft,
            tpot_ms=0.0 if already_applied else (projected_tpot or 0.0) - (base_tpot or 0.0),
        ),
        slo=dict(
            ttft=(target_ttft is None or result.ttft_ms <= target_ttft),
            tpot=(target_tpot is None or (projected_tpot or 0.0) <= target_tpot),
            target_ttft_ms=target_ttft,
            target_tpot_ms=target_tpot,
        ),
        source="theoretical_fine_slo_projection",
    )
