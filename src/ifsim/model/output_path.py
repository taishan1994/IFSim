"""Logits, token sampling, CPU service and final byte delivery."""

import itertools
from dataclasses import replace
from math import ceil, log2

from ifsim.hardware.core import dimensions, positive
from ifsim.execution_engine.accounting import charge, device


def apply(
    r,
    m,
    o,
    top_k=1,
    top_p=1.0,
    temperature=False,
    penalties=False,
    cpu_cores=1,
    tokenize_tps=None,
    detokenize_tps=None,
    queue_ms=0.0,
    scheduler_ms=0.0,
    rtt_ms=0.0,
    network_gbs=None,
    bytes_per_token=4,
    stream_tokens=1,
    sample=True,
):
    dimensions(
        top_k=top_k,
        cores=cpu_cores,
        bytes_per_token=bytes_per_token,
        stream=stream_tokens,
    )
    if not 0 < top_p <= 1 or top_k > m.vocab or min(queue_ms, scheduler_ms, rtt_ms) < 0:
        raise ValueError("invalid output path")
    if "pipeline" in r.extensions:
        raise ValueError("output_path requires a synchronized batch")
    for rate in [tokenize_tps, detokenize_tps, network_gbs]:
        if rate is not None:
            positive(rate=rate)
    p = r.plan
    gpu = device(o)
    prompt = o.get("prompt", 512)
    n = o.get("output", 128)
    waves = ceil(p.requests / cpu_cores)
    cpu_in = waves * prompt * 1000 / tokenize_tps if tokenize_tps else 0
    cpu_out = waves * 1000 / detokenize_tps if detokenize_tps else 0
    width = ceil(m.vocab / p.tp) if not o.get("gather_logits") else m.vocab
    rows = p.batch
    ops = (
        rows
        * width
        * (
            1
            + int(temperature)
            + 2 * int(penalties)
            + ceil(log2(top_k))
            + (5 if top_p < 1 else 0)
        )
    )
    sampling = (
        max(ops / (gpu.scalar * 1e9), rows * width * 2 / (gpu.bandwidth * 1e6))
        if sample
        else 0.0
    )
    # Merge local candidates before broadcasting the selected token.
    merge = rows * top_k * 8 * (p.tp - 1) if not o.get("gather_logits") else 0
    broadcast = 4 * rows * ceil(log2(p.tp * p.pp))
    sync = (merge + broadcast) / (gpu.link * 1e6) if sample else 0.0
    transfer = p.requests * bytes_per_token / (network_gbs * 1e6) if network_gbs else 0
    inbound = cpu_in + queue_ms + rtt_ms / 2 + prompt * transfer
    gaps = r.decode_intervals or [r.tpot_ms] * (n - 1)
    gpu_end = inbound
    host = wire = 0.0
    visible = []
    server = []
    for i, ms in enumerate([r.ttft_ms, *gaps], 1):
        gpu_end += ms + scheduler_ms + sampling + sync
        server.append(gpu_end)
        host = max(host, gpu_end) + cpu_out
        if not i % stream_tokens or i == n:
            count = i - len(visible)
            wire = max(host, wire) + transfer * count
            visible.extend([wire + rtt_ms / 2] * count)
    d = (visible[-1] - visible[0]) / max(1, n - 1)
    report = {
        "logits_ms": inbound + scheduler_ms + r.ttft_ms,
        "server_ms": server,
        "visible_ms": visible,
        "sampling_ms": sampling,
        "sync_ms": sync,
        "tokenize_ms": cpu_in,
        "detokenize_ms": cpu_out,
    }
    out = charge(
        r, o, "output_path", report, visible[0] - r.ttft_ms, d - (r.tpot_ms or 0)
    )
    return replace(
        out, decode_intervals=tuple(b - a for a, b in itertools.pairwise(visible))
    )
