"""Paired deterministic theory replays with the same input geometry."""

from dataclasses import asdict

from ifsim.hardware.device import DEVICES
from ifsim.serving.continuous import Request
from ifsim.hardware.core import dimensions
from ifsim.serving.pd import PDConfig
from ifsim.serving.traffic import RolePool, TrafficConfig


def crosscheck(
    model, *, device=DEVICES["h100"], prompt=32, output=4, tolerance_ms=1e-7, **options
):
    from ifsim.planner import predict

    dimensions(prompt=prompt, output=output)
    common = dict(device=device, prompt=prompt, output=output, token_slo={}, **options)
    a = predict(model, exact_decode=True, **common)
    b = predict(model, requests=[Request("0", prompt, output)], **common)
    c = predict(
        model,
        pd=PDConfig(prefill_device=device),
        traffic=TrafficConfig(
            qps=1,
            arrivals="regular",
            duration_ms=1,
            warmup_ms=0,
            role_pool=RolePool(initial="H", mode="static"),
        ),
        **common,
    )
    rows = {}
    for label, metrics in [
        ("static", a.extensions),
        ("continuous", b.metrics),
        ("hybrid", c.metrics),
    ]:
        t = metrics["tokens"]
        rows[label] = {
            "ttft_ms": t["mean_ttft_ms"],
            "tpot_ms": t["mean_tpot_ms"],
            "intervals": t["intervals"],
        }
    errors = {
        name: {
            k: (row[k] or 0) - (rows["static"][k] or 0) for k in ("ttft_ms", "tpot_ms")
        }
        for name, row in rows.items()
    }
    return {
        "rows": rows,
        "deltas_ms": errors,
        "aligned": all(
            abs(x) <= tolerance_ms for e in errors.values() for x in e.values()
        )
        and all(x["intervals"] == output - 1 for x in rows.values()),
        "snapshot": {
            "model": asdict(model),
            "device": asdict(device),
            "prompt": prompt,
            "output": output,
            "options": options,
            "seed": 0,
            "tolerance_ms": tolerance_ms,
        },
    }
