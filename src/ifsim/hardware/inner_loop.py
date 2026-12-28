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
            allocation = estimate["shared_per_cta"]
            if (
                allocation * estimate["resident"] > resources.profile.smem_per_sm
                or allocation > resources.profile.smem_per_cta
            ):
                raise Incompatible("pipeline buffers exceed tile residency")
        else:
            allocation = live * ceil(tk * (min(rows, 64) + min(n, 64)) * d.operand_bytes)
        if cfg.smem_bytes is not None and allocation > cfg.smem_bytes:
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
        if cfg.staged:
            from .stages import service as stages_time
            res = estimate.get("resource_us", {})
            sfu_rate = cfg.sfu_gops or (resources.profile and resources.profile.sfu_gops)
            sfu = d.special/(sfu_rate*1e6) if sfu_rate else 0.
            cvt = d.auxiliary/(cfg.conversion_gops*1e6) if cfg.conversion_gops else (
                res.get("scalar", 0.)/1000 if estimate else
                d.auxiliary * 1000/(resources.compute().conversion or resources.compute().scalar))
            vector = d.vector/(cfg.vector_gops*1e6) if cfg.vector_gops else d.vector_ms
            tensor = res.get("tensor", 0.)/1000 if estimate else max(0, d.compute-d.vector_ms)
            l2 = res.get("l2", 0.)/1000
            if d.other > max(l2, service):
                l2 = d.other
            timed, ticks = stages_time(
                cfg, k, tk, live, max(d.hbm-store, l2), cvt,
                service * cfg.bank_conflict, max(issue, tensor), max(vector, sfu),
                store, padded=bool(tile), trace=cfg.keep_steps)
            timed += d.delay
            x.detail.update(staged_ms=timed, conversion_ms=cvt,
                            onchip_ms=service * cfg.bank_conflict, tensor_ms=tensor,
                            vector_ms=vector, sfu_ms=sfu if sfu_rate else None,
                            sfu_gops=sfu_rate, tail_k=k-(parts-1)*tk,
                            queue_depth=min(parts, cfg.queue_depth or live),
                            selected_tile=tile or None, pipeline_timepoints=ticks)
            stats["staged_kernels"] += 1
        else:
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
            buffer_bytes=allocation,
        )
        x.op = x.op._replace(ms=timed)
