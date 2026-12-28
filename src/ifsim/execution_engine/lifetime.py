"""Half-open allocation lifetimes, per-stage peaks and capacity checks."""

from collections import defaultdict
from dataclasses import replace
from math import ceil, isfinite

from ifsim.hardware.core import dimensions
from ifsim.execution_engine.accounting import device
from .reservation import logical_stage, physical_size, reprice
from ifsim.planner.integration import current


def apply(
    r, m, o, allocations, alignment=256, replace_workspace=False, phase="prefill"
):
    dimensions(alignment=alignment)
    events = r.extensions.get("graph", {}).get(phase, {}).get("events", {})

    def resolve(value, edge):
        if isinstance(value, str):
            if value not in events:
                raise ValueError("unknown graph event")
            return events[value][edge + "_ms"]
        if not isfinite(value) or value < 0:
            raise ValueError("invalid memory event time")
        return value

    changes = defaultdict(list)
    sizes = {}
    for i, a in enumerate(allocations):
        dimensions(size=a["bytes"])
        key = (a.get("stage", 0), a.get("storage", i))
        if key[0] not in range(len(r.stages)):
            raise ValueError("invalid stage")
        if sizes.setdefault(key, a["bytes"]) != a["bytes"]:
            raise ValueError("alias size mismatch")
        start, end = resolve(a["start"], "start"), resolve(a["end"], "end")
        if end <= start:
            raise ValueError("empty lifetime")
        changes[key[0]].extend([(start, 1, i), (end, -1, i)])
    execution = r.execution or {}
    previous = execution.get("integrated_memory")
    cfg = current().arena if previous else None
    cap = execution.get("integrated_capacity_bytes", device(o).gib * 2**30)
    stages = []
    reports = []
    for idx, s in enumerate(r.stages):
        base = replace(s, activation=0) if replace_workspace else s
        logical = logical_stage(base, previous[idx]) if previous else base
        refs = defaultdict(int)
        peak = used = raw = 0
        timeline = []
        at = None
        oom = None
        for t, sign, i in sorted(changes[idx]):
            a = allocations[i]
            k = a.get("storage", i)
            refs[k] += sign
            if refs[k] == int(sign == 1):
                raw += sign * a["bytes"]
                used += sign * ceil(a["bytes"] / alignment) * alignment
            if used > peak:
                peak, at = used, t
            resident = physical_size(
                replace(logical, activation=logical.activation + used), cfg, idx % r.plan.pp
            )
            if resident > cap and oom is None:
                oom = {"at_ms": t, "allocation": a.get("name", i)}

            timeline.append(
                {
                    "at_ms": t,
                    "used_bytes": used,
                    "resident_bytes": resident,
                    "fragment_bytes": used - raw,
                    "allocation": i,
                    "delta_ref": sign,
                }
            )
        stages.append(replace(base, activation=base.activation + peak))
        reports.append(
            {
                "stage": idx,
                "peak_extra": peak,
                "at_ms": at,
                "oom": oom,
                "timeline": timeline,
            }
        )
    out = replace(r, extensions={**r.extensions, "lifetime": reports})
    if previous:
        return reprice(out, stages)
    return replace(out, stages=tuple(stages),
                   fits=(r.fits or replace_workspace) and all(s.total <= cap for s in stages))
