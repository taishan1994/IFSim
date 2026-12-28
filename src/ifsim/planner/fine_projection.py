"""SLO projection for opt-in fine theoretical charges."""


def project(result, charge, options, baseline=None):
    baseline = baseline or {}
    if not hasattr(result, "ttft_ms") or not hasattr(result, "tpot_ms"):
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
            ttft_ms=result.ttft_ms - base_ttft,
            tpot_ms=(projected_tpot or 0.0) - (base_tpot or 0.0),
        ),
        slo=dict(
            ttft=(target_ttft is None or result.ttft_ms <= target_ttft),
            tpot=(target_tpot is None or (projected_tpot or 0.0) <= target_tpot),
            target_ttft_ms=target_ttft,
            target_tpot_ms=target_tpot,
        ),
        source="theoretical_fine_slo_projection",
    )
