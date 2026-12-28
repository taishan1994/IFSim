"""Robust SLO bounds derived from fine theoretical sensitivity rows."""


def summarize(sensitivity, confidence=0.95):
    rows = (sensitivity or {}).get("rows", ())
    if not rows:
        return dict(enabled=False, source="theoretical_fine_robust")
    from .robust import bounds

    return dict(
        enabled=True,
        confidence=confidence,
        ttft_ms=bounds([x["ttft_ms"] for x in rows], confidence),
        tpot_ms=bounds([x["tpot_ms"] for x in rows], confidence),
        output_tps=bounds([x["output_tps"] for x in rows], confidence),
        source="theoretical_fine_robust",
    )
