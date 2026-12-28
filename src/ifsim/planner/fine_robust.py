"""Robust SLO bounds derived from fine theoretical sensitivity rows."""


def summarize(sensitivity, confidence=0.95, limits=None, required=False):
    rows = (sensitivity or {}).get("rows", ())
    if not rows:
        return dict(enabled=False, required=bool(required), met=not required,
                    limits=dict(limits or {}),
                    violations=("unavailable",) if required else (),
                    source="theoretical_fine_robust")
    from .robust import bounds

    report = dict(
        enabled=True,
        required=bool(required),
        confidence=confidence,
        ttft_ms=bounds([x["ttft_ms"] for x in rows], confidence),
        tpot_ms=bounds([x["tpot_ms"] for x in rows], confidence),
        output_tps=bounds([x["output_tps"] for x in rows], confidence),
        limits=dict(limits or {}),
        source="theoretical_fine_robust",
    )
    violations = []
    if (
        report["limits"].get("max_ttft_ms") is not None
        and report["ttft_ms"]["upper"] > report["limits"]["max_ttft_ms"]
    ):
        violations.append("max_ttft_ms")
    if (
        report["limits"].get("max_tpot_ms") is not None
        and report["tpot_ms"]["upper"] > report["limits"]["max_tpot_ms"]
    ):
        violations.append("max_tpot_ms")
    if (
        report["limits"].get("min_output_tps") is not None
        and report["output_tps"]["lower"] < report["limits"]["min_output_tps"]
    ):
        violations.append("min_output_tps")
    report["violations"] = tuple(violations)
    report["met"] = not violations
    return report
