"""Page-rounded tensor lifetimes and releases in the committed serving clock."""
from math import ceil, inf, nextafter
from types import SimpleNamespace

from ifsim.distributed.plan import Plan
from .arena import arena


def lifetime(steps, table, cfg, stats):
    from ifsim.planner.pricing import applied
    applied("lifetimes")
    spans, entries = [], {}
    at = 0.
    for s in steps:
        stop = max(at + s.op.ms, nextafter(at, inf))
        spans.append((at, stop))
        at = stop
    for ident, row in table.items():
        if row["kind"] != "activation" or row["alias"] or not row["allocation"]:
            continue
        entries.setdefault(row["stage"], []).append(dict(
            bytes=row["allocation"], storage=ident,
            start=spans[row["producer"]][0], end=spans[row["last_use"]][1],
            delay_ms=cfg.release_us / 1000))
    for i, allocations in entries.items():
        usage = sweep(allocations, cfg.page)
        stats[f"tensor_extent_{i}"] = usage["extent"]
        stats[f"tensor_live_{i}"] = usage["peak"]
        for edge in usage["trace"]:
            row = table[edge["storage"]]
            if edge["delta"] > 0:
                row.update(offset_in_workspace=edge["offset"], allocated_at_ms=edge["time"])
            else:
                row.update(released_at_ms=edge["time"])


def sweep(allocations, page, capacity=None):
    bound = sum((1 + ceil(a["bytes"] / a.get("page", page))) * a.get("page", page)
                for a in allocations)
    return arena(SimpleNamespace(plan=Plan()), None, {}, {}, allocations=allocations,
                 page=page, capacity=capacity or max(1, bound), include_base=False,
                 align_offsets=True)["gpus"][0]


def leases(cost, cfg, start, end, capacity):
    """Return the earliest retry boundary if an external lease obstructs a stage."""
    release = inf
    for row in cost["integrated_memory"]:
        stage = row["stage"]
        events = [dict(bytes=v.bytes, page=v.page or cfg.page, start=v.start,
                       end=v.end, storage=v.storage or j, delay_ms=v.delay_ms)
                  for j, v in enumerate(cfg.leases) if v.stage in (None, stage)]
        if not events:
            continue
        # External reservations own their address ranges until the release fence.
        active = [a for a in events if a["start"] < end and a["end"] + a["delay_ms"] > start]
        if not active:
            continue
        extra = sweep(active, cfg.page)
        total = row["peak_bytes"] + extra["extent"]
        row["extra_extent_bytes"] += extra["extent"]
        row["extra_live_bytes"] += extra["peak"]
        row["holes_bytes"] += extra["extent"] - extra["peak"]
        row.update(lease_extent_bytes=extra["extent"], lease_peak_bytes=extra["peak"])
        if total > capacity:
            release = min(release, min(a["end"] + a["delay_ms"] for a in active))
        row.update(peak_bytes=total, reserved_bytes=total, largest_free_bytes=max(0, capacity-total),
                   used_bytes=row["used_bytes"]+extra["peak"])
        if total > cost["peak_bytes"]:
            cost.update(peak_bytes=total, peak_stage=dict(cost["peak_stage"], reserve=cost["peak_stage"]["reserve"]+total-cost["peak_bytes"]))
    return release


def pins(moves):
    return [dict(storage=e["request"] if "request" in e else e.get("id"),
                 src=(e["src_replica"], e["src_rank"]), dst=(e["dst_replica"], e["dst_rank"]),
                 start_ms=e["queued_ms"], release_ms=e["end_ms"], bytes=e["bytes"])
            for e in moves]


class Retirement:
    """Per-worker fences for scratch extents, never persistent model/graph bytes."""

    def __init__(self, arena):
        self.cfg=arena
        self.retired={}
        self.serial=0

    def complete(self,worker,rows,now):
        from ifsim.planner.integration import Allocation
        self.serial+=1
        span=self.cfg.retire_us/1000
        if not span:
            return
        sizes={}
        for row in rows:
            stage=row["stage"]
            amount=row["extra_extent_bytes"]-row.get("lease_extent_bytes",0)
            sizes[stage]=max(sizes.get(stage,0),amount)
        self.retired.setdefault(worker,[]).extend(
            Allocation(bytes=int(size),storage=f"retired/{self.serial}/{stage}",stage=stage,
                       start=now,end=now+span,page=1) for stage,size in sizes.items() if size)

    def at(self,worker,now):
        from dataclasses import replace
        held=[x for x in self.retired.get(worker,()) if x.end>now]
        self.retired[worker]=held
        return replace(self.cfg,leases=self.cfg.leases+tuple(held)) if held else self.cfg
