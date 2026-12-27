"""Streaming GEMM inner-loop overlap, derived from the selected K tile."""

from math import ceil
from ifsim.serving.schedule import Incompatible


def pipeline_time(tiles, buffers, load, compute):
    """Closed form of hardware.buffering for equal portions and two engines."""
    if buffers == 1:
        return tiles * (load + compute)
    return load + compute + (tiles - 1) * max(load, compute)


def price_pipeline(steps, resources, cfg, stats):
    stats.update(pipeline_delta_ms=0, pipeline_kernels=0, pipeline_steps=0)
    for x in steps:
        if not x.demand or not x.demand.matrix:
            continue
        d = x.demand
        rows, k, n = x.op.shape[:3]
        estimate = d.estimate or {}
        tile = estimate.get("tile", {})
        tk = cfg.tile_k or tile.get("k", 32)
        if tile and cfg.tile_k and tk != tile["k"]:
            raise Incompatible("configure hardware K tiles in execution_profile")
        stages = cfg.buffers or tile.get("stages", 2)
        parts = ceil(k / tk)
        live = min(stages, parts)
        if tile:
            bytes_per = ceil(estimate["shared_per_cta"] / tile["stages"])
            if (
                live * bytes_per * estimate["resident"] > resources.profile.smem_per_sm
                or live * bytes_per > resources.profile.smem_per_cta
            ):
                raise Incompatible("pipeline buffers exceed tile residency")
        else:
            bytes_per = ceil(tk * (min(rows, 64) + min(n, 64)) * d.operand_bytes)
        if cfg.smem_bytes is not None and live * bytes_per > cfg.smem_bytes:
            raise Incompatible("pipeline shared memory budget")
        # Staged reads and output stores consume the same HBM ports.
        output = rows * n * (1 if x.detail.get("fusion") == "gate" else 2)
        store = d.hbm * min(1, output / x.op.hbm) if x.op.hbm else 0
        load = (d.hbm - store) / parts + cfg.latency_us / 1000
        service = (estimate.get("resource_us") or {}).get("smem", 0) / 1000
        issue = d.flops / (cfg.issue_gops * 1e6) if cfg.issue_gops else 0
        compute = max(d.compute, d.other, service * cfg.bank_conflict, issue) / parts
        if cfg.loader_fraction is not None:
            load = (
                load - cfg.latency_us / 1000
            ) / cfg.loader_fraction + cfg.latency_us / 1000
            compute /= 1 - cfg.loader_fraction
        timed = pipeline_time(parts, live, load, compute) + store + d.delay
        stats.update(
            pipeline_delta_ms=timed - x.op.ms, pipeline_kernels=1, pipeline_steps=parts
        )
        x.detail.update(
            k_tiles=parts,
            buffers=live,
            load_ms=load,
            compute_tile_ms=compute,
            store_ms=store,
            buffer_bytes=live * bytes_per,
        )
        x.op = x.op._replace(ms=timed)
