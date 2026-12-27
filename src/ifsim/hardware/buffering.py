"""A single warp-group pipeline. Buffers are reused after compute completes."""

from math import ceil
from .core import dimensions, positive
from .device import DEVICES


def buffering(
    result,
    model,
    options,
    reports,
    *,
    tiles,
    buffers,
    load_bytes=None,
    flops=None,
    issue_ops=0,
    issue_gops=None,
    smem_bytes=None,
    registers=0,
    register_limit=None,
    bank_conflict=1,
    smem_gbs=None,
    smem_io=0,
    latency_us=0,
    dtype=None,
    warps=None,
):
    dimensions(tiles=tiles, buffers=buffers, bank_conflict=bank_conflict)
    if load_bytes is None:
        load_bytes = ceil(reports["transactions"]["hbm_bytes"] / tiles)
    if flops is None:
        flops = ceil(sum(x["flops"] for x in reports["tensors"]["operators"]) / tiles)
    if min(load_bytes, flops, latency_us, smem_io, issue_ops, registers) < 0:
        raise ValueError("negative demand")
    if (
        smem_bytes is not None
        and buffers * load_bytes > smem_bytes
        or register_limit is not None
        and registers > register_limit
    ):
        raise ValueError("tile not resident")
    hw = options.get("device", DEVICES["h100"]).hardware(
        dtype or options.get("dtype", "bf16")
    )
    load = 1000 * load_bytes / hw.hbm
    compute = 1000 * flops / hw.tensor
    if warps:
        dimensions(**warps)
        ratio = warps["loader"] / (warps["loader"] + warps["compute"])
        load /= ratio
        compute /= 1 - ratio
    load += latency_us / 1000
    if issue_ops:
        positive(issue=issue_gops or 0)
        compute = max(compute, issue_ops / (issue_gops * 1e6))
    if smem_io:
        positive(smem=smem_gbs or 0)
        compute = max(compute, smem_io * bank_conflict / (smem_gbs * 1e6))
    copies = done = 0
    trace = []
    for i in range(tiles):
        start = max(copies, trace[i - buffers]["end"] if i >= buffers else 0)
        copies = start + load
        begin = max(copies, done)
        done = begin + compute
        trace.append(
            dict(
                tile=i,
                buffer=i % buffers,
                start=start,
                ready=copies,
                compute=begin,
                end=done,
            )
        )
    return dict(
        ms=done,
        fill_ms=load,
        steady_ms=done - load - compute,
        drain_ms=compute,
        serial_ms=tiles * (load + compute),
        trace=trace,
    )
