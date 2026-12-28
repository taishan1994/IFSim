"""Overlap is bounded by work that survives local kernel optimization."""

from collections import defaultdict
from ifsim.distributed.context_layout import hidden_ms
from ifsim.operators.moe import pipeline


def reconcile(steps, program, work, stats, policy):
    groups = defaultdict(list)
    active = None
    ring = None
    for x in steps:
        key = id(x.op)
        if key in program.rings:
            ring = x
        elif ring and x.op.name == "attention":
            pairs, raw, fraction = program.rings[id(ring.op)]
            window = x.op.ms
            ring.detail.update(overlap_window_ms=window, step_pairs=tuple(pairs))
            if not policy.network:
                hidden = hidden_ms(pairs, window, raw, fraction)
                ring.detail.update(network_raw_ms=raw, hidden_ms=hidden)
                stats["overlap_delta_ms"] += raw - hidden - ring.op.ms
                ring.op = ring.op._replace(ms=raw - hidden)
            ring = None
        if key in program.exchanges:
            chunk, detail, _ = program.exchanges[key]
            if x.op.name == "dispatch":
                active = [x, None, 0., detail]
                groups[x.stage, x.layer].append(active)
            else:
                active[1] = x
                active = None
        elif active and x.op.name.startswith("expert_"):
            active[2] += x.op.ms

    if program.rings and not policy.network:
        rings = [x for x in steps if x.op.name == "cp_ring_kv"]
        work["ring_raw_ms"] = sum(x.detail["network_raw_ms"] for x in rings)
        work["ring_hidden_ms"] = sum(x.detail["hidden_ms"] for x in rings)
        work["ring_exposed_ms"] = sum(x.op.ms for x in rings)
    if not groups:
        return
    hidden = exposed = compute = 0.
    for chunks in groups.values():
        windows = [c[2] for c in chunks]
        compute += sum(windows)
        before = [c[3]["dispatch_us"] / 1000 for c in chunks]
        after = [c[3]["combine_us"] / 1000 for c in chunks]
        vd, vr = pipeline(before, windows, after, chunks[0][3]["overlap"])
        for i, (d, r, _, detail) in enumerate(chunks):
            for x, raw, visible, at in ((d, before[i], vd[i], i-1), (r, after[i], vr[i], i+1)):
                window = windows[at] if 0 <= at < len(chunks) else 0
                x.detail.update(network_raw_ms=raw, hidden_ms=raw-visible,
                                overlap_window_ms=window, overlap_chunk=at if window else None,
                                critical_rank=detail["critical_rank"], rank_us=detail["rank_us"])
                stats["overlap_delta_ms"] += visible - x.op.ms
                exchange = program.exchanges[id(x.op)]
                x.op = x.op._replace(ms=visible)
                # Retain the original association for the physical routing pass.
                program.exchanges[id(x.op)] = exchange
                hidden += raw - visible
                exposed += visible
    work["moe_expert_ms"] = compute
    work["moe_hidden_ms"] = hidden
    work["moe_exposed_ms"] = exposed
