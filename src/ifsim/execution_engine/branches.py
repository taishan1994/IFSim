"""Projection forks share SM, memory and on-chip service on an event clock."""

from .events import replay
from ifsim.model.dependencies import forks


def arbitrate(steps, cfg, stats, policy):
    stats.update(forks=0, parallel_saved_ms=0, reservation_ms=0)
    demands = {}
    setup = policy.kernel_us / 1000
    for i, x in enumerate(steps):
        d = x.demand
        if not d:
            continue
        # Explicit reservations describe external work only. The self-generated
        # DMA demand is accounted by the service scheduler after this pass.
        use = dict(hbm=d.hbm / (1 - cfg.hbm_reserved), onchip=d.other)
        use["scalar" if d.scalar else "tensor"] = d.compute / (1 - cfg.compute_reserved)
        ms = max(x.op.ms, max(use.values()) + setup + d.delay)
        stats["reservation_ms"] += ms - x.op.ms
        x.op = x.op._replace(ms=ms)
        if ms:
            demands[i] = {k: min(1, t / ms) for k, t in use.items() if t}
    if cfg.streams == 1:
        return
    for group in forks(steps):
        nodes = [
            dict(
                id=i,
                ms=steps[i].op.ms,
                load=demands[i],
                deps=deps,
                stream=j % cfg.streams,
            )
            for j, (i, deps) in enumerate(group)
        ]
        result = replay(nodes)
        serial = sum(n["ms"] for n in nodes)
        elapsed = result["ms"]
        stats["forks"] += 1
        stats["parallel_saved_ms"] += max(0, serial - elapsed)
        # Allocate wall time, preserving aggregate work and each kernel's HBM
        # lower bound for downstream serial-equivalent stage consumers.
        hbm = result["resource_ms"].get("hbm", 0)
        slack = max(0, elapsed - hbm)
        elastic = serial - hbm
        for node in nodes:
            i = node["id"]
            x = steps[i]
            share = x.op.ms * node["load"].get("hbm", 0)
            assigned = (
                share + slack * (x.op.ms - share) / elastic
                if elastic > 1e-15
                else x.op.ms
            )
            if policy.trace or policy.ledger:
                event = result["events"][i]
                x.detail.update(
                    isolated_ms=x.op.ms,
                    fork=group[0][0],
                    fork_start_ms=event["start_ms"],
                    fork_end_ms=event["end_ms"],
                    fork_ms=elapsed,
                    critical=i in result["critical_path"],
                    load=node["load"],
                )
            x.op = x.op._replace(ms=assigned)
