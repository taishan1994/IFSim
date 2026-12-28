"""Scale sweep for opt-in fine theoretical charges."""


def sweep(
    result,
    charge,
    projection,
    options,
    scales=(0.5, 1.0, 1.5),
    event_applied=False,
):
    if not charge.get("enabled"):
        return dict(enabled=False, rows=(), source="theoretical_fine_sensitivity")
    base = projection.get("baseline", {})
    base_ttft = float(base.get("ttft_ms", getattr(result, "ttft_ms", 0)))
    base_tpot = float(base.get("tpot_ms", getattr(result, "tpot_ms", 0)) or 0)
    output = max(0, int(options.get("output", 128)) - 1)
    requests = getattr(getattr(result, "plan", None), "requests", 1) or 1
    rows = []
    for factor in scales:
        # Event replay has already materialized one theoretical charge in the
        # request timeline.  The sweep reports that observed baseline rather
        # than applying the same charge again to every hypothetical row.
        ttft = base_ttft if event_applied else base_ttft + factor * charge.get("prefill_ms", 0)
        tpot = base_tpot if event_applied else base_tpot + factor * charge.get("decode_ms", 0)
        tps = 1000 * requests * (output + 1) / max(ttft + output * tpot, 1e-12)
        rows.append(
            dict(
                scale=factor,
                ttft_ms=ttft,
                tpot_ms=tpot,
                output_tps=tps,
                total_charge_ms=0.0 if event_applied else factor * charge.get("total_ms", 0),
            )
        )
    return dict(
        enabled=True,
        rows=rows,
        monotonic_tpot=all(a["tpot_ms"] <= b["tpot_ms"] for a, b in zip(rows, rows[1:])),
        source=(
            "theoretical_fine_sensitivity_event_replay"
            if event_applied
            else "theoretical_fine_sensitivity"
        ),
    )
