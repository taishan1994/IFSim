"""Capacity-constrained routing over physical expert replicas."""

from collections import Counter
from math import ceil

from ifsim.hardware.core import positive
from ifsim.serving.schedule import Incompatible
from ifsim.execution_engine.accounting import charge, device


def apply(
    r,
    m,
    o,
    routes,
    replicas=None,
    capacity_factor=1,
    overflow="drop",
    cold=False,
    phase="prefill",
):
    p = r.plan
    positive(capacity=capacity_factor)
    if (
        not m.experts
        or p.ep < 2
        or p.pp != 1
        or m.shared_dim
        or any(not m.routed(i) for i in range(m.layers))
    ):
        raise Incompatible(
            "expert replay needs fully routed EP, no shared expert, PP=1"
        )
    if (
        o.get("quant")
        or o.get("quant_overrides")
        or not o.get("fused_swiglu", True)
        or o.get("decode_batch")
        or len(r.chunk_report) > 1
        or o.get("dtype", "bf16") != "bf16"
        or o.get("moe")
        or phase not in ("prefill", "decode")
    ):
        raise ValueError("use base BF16 MoE ledgers")
    if overflow not in ("drop", "reroute"):
        raise ValueError("unknown overflow")
    tokens = p.batch * (o.get("prompt", 512) if phase == "prefill" else 1)
    if len(routes) != p.ep or any(len(src) != tokens for src in routes):
        raise Incompatible("one ordered list of token choices per EP source")
    owners = [[i // (m.experts // p.ep)] for i in range(m.experts)]
    copies = Counter()
    for e, dst in replicas or []:
        if e not in range(m.experts) or dst not in range(p.ep) or dst in owners[e]:
            raise ValueError("invalid replica")
        owners[e].append(dst)
        copies[dst] += 1
    count = tokens * p.ep * m.top
    limit = ceil(capacity_factor * count / m.experts)
    load = Counter()
    rank = Counter()
    tx = Counter()
    rx = Counter()
    redirected = dropped = 0
    for src, seq in enumerate(routes):
        for choices in seq:
            if (
                len(choices) < m.top
                or len(set(choices)) != len(choices)
                or not set(choices) <= set(range(m.experts))
            ):
                raise ValueError("invalid expert preferences")
            accepted = 0
            for j, e in enumerate(choices):
                if accepted == m.top or j >= m.top and overflow == "drop":
                    break
                candidates = [d for d in owners[e] if load[d, e] < limit]
                if not candidates:
                    continue
                d = min(candidates, key=lambda d: (rank[d], d != src, d))
                load[d, e] += 1
                rank[d] += 1
                accepted += 1
                redirected += int(j >= m.top)
                if src != d:
                    tx[src] += 1
                    rx[d] += 1
            dropped += m.top - accepted
    gpu = device(o)
    width = m.expert_dim // p.tp
    weight = 6 * m.hidden * width
    extra = weight * max(copies.values(), default=0) * m.layers
    compute = []
    for d in range(p.ep):
        flops = 6 * rank[d] * m.hidden * width
        data = weight * sum(1 for dst, e in load if dst == d and load[dst, e]) + rank[
            d
        ] * (4 * m.hidden + 6 * width)
        compute.append(max(flops / (gpu.bf16 * 1e9), data / (gpu.bandwidth * 1e6)))
    network = max([0, *tx.values(), *rx.values()]) * 4 * m.hidden / (gpu.link * 1e6)
    target = (network + max(compute)) * m.layers
    existing = getattr(r, phase + "_ms")
    delta = target - sum(
        existing.get(k, 0)
        for k in ("gate_up", "silu_mul", "down", "dispatch", "combine")
    )
    report = {
        "assignments": count,
        "accepted": sum(rank.values()),
        "dropped": dropped,
        "rerouted": redirected,
        "capacity": limit,
        "rows": [rank[d] for d in range(p.ep)],
        "remote": sum(tx.values()),
        "replica_bytes": extra,
    }
    copy = weight * sum(copies.values()) * m.layers / (gpu.link * 1e6) if cold else 0
    return charge(
        r,
        o,
        "experts",
        report,
        copy + (delta if phase == "prefill" else 0),
        delta if phase == "decode" else 0,
        extra,
    )
