"""Robust SLO bounds derived from fine theoretical sensitivity rows."""


def summarize(sensitivity, confidence=0.95, limits=None, required=False):
    from math import isfinite

    if (
        type(confidence) not in (int, float)
        or not isfinite(confidence)
        or not 0 < confidence <= 1
    ):
        raise ValueError("confidence must be finite and in (0, 1]")
    limits = dict(limits or {})
    for key in ("max_ttft_ms", "max_tpot_ms"):
        if key in limits and (
            type(limits[key]) not in (int, float)
            or not isfinite(limits[key])
            or limits[key] < 0
        ):
            raise ValueError(key + " must be finite and nonnegative")
    if "min_output_tps" in limits and (
        type(limits["min_output_tps"]) not in (int, float)
        or not isfinite(limits["min_output_tps"])
        or limits["min_output_tps"] < 0
    ):
        raise ValueError("min_output_tps must be finite and nonnegative")
    rows = (sensitivity or {}).get("rows", ())
    if not rows:
        return dict(enabled=False, required=bool(required), met=not required,
                    limits=limits,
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
        limits=limits,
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
