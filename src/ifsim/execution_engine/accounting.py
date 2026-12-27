"""Apply phase deltas and capacity checks exactly once."""

from dataclasses import replace
from math import isfinite
from ..hardware import DEVICES


def device(opts):
    return opts.get("device", DEVICES["h100"])


def charge(r, o, name, report, pre=0.0, dec=0.0, extra=0.0, throughput=None):
    n = o.get("output", 128) - 1
    t = r.ttft_ms + pre
    d = (r.tpot_ms or 0) + dec if n else 0.0
    if name == "output_path" and abs(d) < 1e-14:
        d = 0.0
    if (
        not isfinite(t + d + extra)
        or t <= 0
        or d < 0
        or (n and not d and name != "output_path")
        or extra < 0
    ):
        raise ValueError("invalid aggregate time or allocation")
    stages = tuple(replace(s, activation=s.activation + extra) for s in r.stages)
    rate = (
        throughput
        if throughput is not None
        else 1000 * r.plan.requests * (n + 1) / (t + n * d)
    )
    report.update(
        prefill_delta_ms=pre,
        decode_delta_ms=dec if n else 0,
        extra_bytes_per_stage=extra,
    )
    updated = replace(
        r,
        ttft_ms=t,
        tpot_ms=d if n else None,
        output_tps=rate,
        combined_output_tps=rate
        * (1 + r.background_tokens / (r.plan.requests * (n + 1))),
        prefill_ms={**r.prefill_ms, name: pre},
        decode_ms={**r.decode_ms, name: dec} if n else r.decode_ms,
        decode_intervals=tuple(x + dec for x in r.decode_intervals),
        stages=stages,
        fits=r.fits and all(s.total <= device(o).gib * 2**30 for s in stages),
        extensions={**r.extensions, name: report},
    )
    if extra and (r.execution or {}).get("integrated_memory"):
        from .reservation import reprice

        # A new alignment can consume existing slack.
        return reprice(replace(updated, fits=r.fits), stages)
    return updated
