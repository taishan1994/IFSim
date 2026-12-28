"""Convert logical residency and optional temporary aliases to a contiguous peak."""

from dataclasses import replace
from functools import lru_cache
from math import ceil
from types import SimpleNamespace
from ifsim.distributed.plan import Plan
from .arena import arena


@lru_cache(maxsize=256)
def _scratch(cfg, stage, offset):
    blocks = [a for a in cfg.allocations if a.stage is None or a.stage == stage]
    if not blocks:
        return 0, 0
    entries = []
    for i, a in enumerate(blocks):
        entries.append(
            dict(
                bytes=a.bytes,
                storage=a.storage or i,
                start=a.start,
                end=a.end,
                page=a.page or cfg.page,
                delay_ms=a.delay_ms,
            )
        )
    if offset:
        entries.insert(
            0,
            dict(
                bytes=offset,
                start=0,
                end=max(b["end"] + b["delay_ms"] for b in entries),
                page=1,
                storage="",
            ),
        )
    bound = sum((ceil(b["bytes"] / b["page"]) + 1) * b["page"] for b in entries)
    trace = arena(
        SimpleNamespace(plan=Plan()),
        None,
        {},
        {},
        allocations=entries,
        capacity=bound,
        include_base=False,
        align_offsets=True,
    )["gpus"][0]
    return trace["peak"] - offset, trace["extent"] - offset


def aligned_size(m, cfg):
    return sum(ceil(n / cfg.page) * cfg.page for n in vars(m).values())


def logical_stage(m, row):
    """Undo exactly the physical surcharge attached to one inventory."""
    return replace(m, reserve=m.reserve - row["padding_bytes"] - row["extra_extent_bytes"])


def physical_size(m, cfg, stage):
    if not cfg:
        return m.total
    base = aligned_size(m, cfg)
    return base + (_scratch(cfg, stage, base)[1] if cfg.allocations else 0)


def charge(memory, cfg, stages):
    if not cfg:
        return memory, []
    from ifsim.planner.pricing import applied
    applied("arena")
    rows = []
    priced = []
    for i, m in enumerate(memory):
        stage = i % stages
        base = aligned_size(m, cfg)
        live, extra = _scratch(cfg, stage, base) if cfg.allocations else (0, 0)
        padding = base - m.total
        charged = replace(m, reserve=m.reserve + padding + extra)
        priced.append(charged)
        rows.append(
            dict(
                stage=stage,
                rank=i // stages,
                logical_bytes=m.total,
                padding_bytes=padding,
                extra_live_bytes=live,
                extra_extent_bytes=extra,
                holes_bytes=extra - live,
                peak_bytes=charged.total,
                **(dict(used_bytes=base+live, reserved_bytes=charged.total,
                        largest_free_bytes=max(0, cfg.capacity_bytes-charged.total)
                        if cfg.capacity_bytes else None, graph_pool_bytes=m.graph_pool,
                        kv_bytes=m.cache, workspace_bytes=m.activation)
                   if cfg.mode != "legacy" else {}),
            )
        )
    return priced, rows


def reprice(result, stages):
    """Remove the previous physical surcharge before growing a logical inventory."""
    execution = result.execution or {}
    existing = execution.get("integrated_memory")
    if not existing:
        return replace(result, stages=tuple(stages))
    from ifsim.planner.integration import current

    cfg = current().arena
    if len(existing) != len(stages):
        raise ValueError("residency stage count changed during repricing")
    logical = [logical_stage(m, prev) for m, prev in zip(stages, existing)]
    priced, rows = charge(logical, cfg, result.plan.pp)
    fits = all(m.total <= execution["integrated_capacity_bytes"] for m in priced)
    return replace(
        result,
        stages=tuple(priced),
        fits=result.fits and fits,
        execution=dict(execution, integrated_memory=rows),
    )
