"""Deterministic ingress and egress worker queues in milliseconds."""

from heapq import heappop, heappush
from dataclasses import replace
from math import isfinite
from ifsim.hardware.core import dimensions
from .continuous import distribution, Request


def host(
    result,
    model,
    options,
    reports,
    *,
    workers=1,
    output_workers=1,
    tokenize_us=0,
    schedule_us=0,
    sample_us=0,
    detokenize_us=0,
    inbound_ms=0,
    outbound_ms=0,
    bytes_per_token=0,
    mbps=None,
):
    from ifsim.planner import predict

    dimensions(workers=workers, output_workers=output_workers)
    if not all(
        isfinite(v) and v >= 0
        for v in (
            tokenize_us,
            schedule_us,
            sample_us,
            detokenize_us,
            inbound_ms,
            outbound_ms,
            bytes_per_token,
        )
    ):
        raise ValueError("invalid service time")
    if bytes_per_token and not (mbps and mbps > 0):
        raise ValueError("provide network throughput")
    wire = 8 * bytes_per_token / (1000 * mbps) if bytes_per_token else 0
    req = options.get("requests")
    if any(
        options.get(k) is not None for k in ("pd", "agent", "traffic", "prefix_cache")
    ):
        raise ValueError("host requires static or continuous requests")
    if req is None:
        trace = [
            Request(str(i), options.get("prompt", 512), options.get("output", 128))
            for i in range(result.plan.requests)
        ]
    else:
        trace = [Request(**r) if isinstance(r, dict) else r for r in req]
    pool = [0.0] * workers
    ready = []
    rows = {}
    for r in sorted(trace, key=lambda x: x.arrival_ms + x.prompt * wire):
        at = r.arrival_ms + inbound_ms + r.prompt * wire
        start = max(at, heappop(pool))
        end = start + (schedule_us + tokenize_us * r.prompt) / 1000
        heappush(pool, end)
        ready.append(replace(r, arrival_ms=end))
        rows[r.id] = dict(
            id=r.id,
            arrival=r.arrival_ms,
            ingress_ms=end - r.arrival_ms,
            queue_ms=start - at,
            token_ms=[],
        )
    if req is not None:
        opts = dict(options, requests=ready)
        for key in ("cards", "batches", "objective", "max_tpot_ms", "max_ttft_ms"):
            opts.pop(key, None)
        x = predict(model, result.plan, **opts)
        times = {r["id"]: r["token_ms"] for r in x.requests}
    else:
        batch = max(pool)
        times = {
            r.id: [
                batch + result.ttft_ms + i * (result.tpot_ms or 0)
                for i in range(r.output)
            ]
            for r in ready
        }
    out = [0.0] * output_workers
    link = 0
    for at, k, i in sorted(
        (t, k, i) for k, ts in times.items() for i, t in enumerate(ts)
    ):
        row = rows[k]
        start = max(at, heappop(out), row.get("last_cpu", 0))
        end = start + (sample_us + detokenize_us) / 1000
        row["last_cpu"] = end
        heappush(out, end)
        link = max(link, end) + wire if wire else end
        row["token_ms"].append(link + outbound_ms)
    gaps = []
    for row in rows.values():
        ts = row["token_ms"]
        row["ttft_ms"] = ts[0] - row["arrival"]
        row["device_ttft_ms"] = times[row["id"]][0] - row["arrival"] - row["ingress_ms"]
        row["latency_ms"] = ts[-1] - row["arrival"]
        gaps.extend(b - a for a, b in zip(ts, ts[1:]))
    return dict(
        requests=list(rows.values()),
        itl_ms=distribution(gaps),
        ttft_ms=distribution(r["ttft_ms"] for r in rows.values()),
        latency_ms=distribution(r["latency_ms"] for r in rows.values()),
    )
