"""Ordered changes of the same kernel ledger, separated from scheduler clocks."""

from collections import Counter
from math import fsum, isclose


def phase(summary):
    effects = dict(
        fusion=summary.get("fusion_delta_ms", 0),
        transactions=summary.get("transactions_delta_ms", 0),
        buffering=summary.get("pipeline_delta_ms", 0),
        setup=summary.get("setup_ms", 0),
        reservation=summary.get("reservation_ms", 0),
        branches=-summary.get("parallel_saved_ms", 0),
        network=summary.get("network_delta_ms", 0),
    )
    for key in ("ownership", "overlap", "operators", "inputs", "feedback", "prefix"):
        if key + "_delta_ms" in summary:
            effects[key] = summary[key + "_delta_ms"]
    base = summary["base_ms"]
    after = summary["ms"]
    delta = fsum(effects.values())
    return dict(
        base_ms=base,
        effects_ms=effects,
        compiled_ms=after,
        delta_ms=delta,
        hbm_bytes=summary["hbm_bytes"],
        wire_bytes=summary.get("wire_bytes", 0),
        reconciled=isclose(base + delta, after, abs_tol=1e-9, rel_tol=1e-9)
        and isclose(delta, summary["delta_ms"], abs_tol=1e-9, rel_tol=1e-9),
    )


def schedule(result):
    data = {}
    for label, work, times, duration in (
        ("prefill", result.prefill_work, result.prefill_ms, result.ttft_ms),
        ("decode", result.decode_work, result.decode_ms, result.tpot_ms),
    ):
        if not work or "integrated_ms" not in work:
            continue
        row = phase(
            {
                k.removeprefix("integrated_"): v
                for k, v in work.items()
                if k.startswith("integrated_")
            }
        )
        # Extensions publish named deltas. Keep submission, external KV,
        # speculation, PP and host adjustments separate from compiled work.
        external = {
            k: v
            for k, v in times.items()
            if k in ("cuda_submit", "kv_reshard")
            or k in result.extensions and (
                k != "pipeline" or label+"_delta_ms" in result.extensions[k]
            )
        }
        predicted = row["compiled_ms"] + fsum(external.values())
        row.update(
            additional_ms=external, total_ms=duration, residual_ms=duration - predicted
        )
        row["reconciled"] &= isclose(predicted, duration, abs_tol=1e-8, rel_tol=1e-9)
        data[label] = row
    return data


def micro_summaries(row):
    return (row.get("pipeline") or {}).get("micro_summaries", ())


def attribution(result):
    if hasattr(result, "stages"):
        if (result.execution or {}).get("integrated") is None:
            return {}
        return dict(
            pricing=dict(
                scope="synchronous",
                phases=schedule(result),
                output_tps=result.output_tps,
                peak_bytes=result.peak.total,
            )
        )
    if not result.metrics.get("integrated"):
        return {}
    totals = {}
    counts = Counter()
    for row in result.timeline:
        if "integrated" not in row:
            continue
        kind = row.get("kind", "round")
        if kind == "round":
            decode = {x["decode"] for x in row["lanes"]}
            kind = (
                "mixed"
                if len(decode) > 1
                else "decode"
                if True in decode
                else "prefill"
            )
        key = str(row["seed"]) + "/" + kind if "seed" in row else kind
        for s in micro_summaries(row) or [row["integrated"]]:
            totals.setdefault(key, Counter()).update(s)
        counts[key] += 1
    phases = {k: dict(rounds=counts[k], **phase(v)) for k, v in totals.items()}
    return dict(
        pricing=dict(
            scope="recorded_rounds",
            phases=phases,
            elapsed_ms=getattr(result, "elapsed_ms", None),
            output_tps=getattr(result, "output_tps", result.metrics.get("output_tps")),
        )
    )
