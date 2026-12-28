"""Recognize actual producer/consumer edges; no user tensor graph is needed."""

from dataclasses import replace
from functools import lru_cache
from math import ceil
from .tensors import TensorSpec


@lru_cache(maxsize=4096)
def payload(rows, cols):
    return TensorSpec((rows, cols)).describe()["logical"]


def shared(a, b):
    """Single-consumer intermediate, bytes written once then read once."""
    if a.layer != b.layer or a.stage != b.stage or not a.demand or not b.demand:
        return None
    x, y = a.op, b.op
    u, v = x.name.removeprefix("expert_"), y.name.removeprefix("expert_")
    if u == "gate_up" and v == "silu_mul":
        r, _, n, *_ = x.shape
        return "gate", payload(r, n)
    if u == "silu" and v == "mul":
        return "activation", x.hbm / 2
    if u == "qz_kv" and v == "qk_norm_rope":
        # Half of Q,Z,K,V is Q,K. The other half remains observable.
        r, _, n, *_ = x.shape
        return "rotary", payload(r, n // 2)
    if u == "router" and v == "route_topk":
        r, _, n, *_ = x.shape
        return "router", payload(r, n)
    if (u, v) in (
        ("sigmoid_mul", "out"),
        ("gated_norm", "gdn_out"),
        ("silu_mul", "down"),
    ) and b.demand.input_bytes is None:
        r, k, *_ = y.shape
        return "prologue", payload(r, k)
    if x.name == y.name + ".dequantize" and y.shape:
        _, k, n, _, active = y.shape
        return "conversion", payload(k, n) * active
    if x.name == y.name + ".quantize" and b.demand.input_bytes:
        return "conversion", b.demand.input_bytes
    return None


def merge(a, b, edge, resources, cfg, buffering=None, joint=False):
    kind, n = edge
    if kind == "conversion" and not cfg.convert:
        return
    if kind == "prologue" and not cfg.recompute:
        return
    if n <= 0 or n > min(a.op.hbm, b.op.hbm):
        return
    matrix = b if b.demand.matrix else a
    # Fusion is a candidate. Reject if its tile would spill or lose residency.
    est = matrix.demand.estimate or {}
    tile = est.get("tile", {})
    regs = tile.get("registers", 32) + (0 if joint and tile else cfg.extra_registers)
    smem = est.get("shared_per_cta", 0) + (0 if joint and tile else cfg.extra_smem)
    if buffering and buffering.smem_bytes and smem > buffering.smem_bytes:
        return
    if regs > cfg.registers or smem > cfg.smem:
        return
    profile = resources.profile
    if profile:
        total = tile.get("threads", 128) * est.get("resident", 1)
        if (
            regs > profile.registers_per_thread
            or regs * total > profile.registers_per_sm
            or smem > profile.smem_per_cta
            or smem * est.get("resident", 1) > profile.smem_per_sm
        ):
            return
    if (a.op.cta or b.op.cta) and not joint:
        return  # explicit CTA schedules own their launch boundaries
    repeats = ceil(b.op.shape[2] / tile.get("n", 128)) if kind == "prologue" else 1
    extra = (repeats - 1) * (a.op.hbm - n)
    if extra >= 2 * n:
        return
    traffic = a.op.hbm + b.op.hbm - 2 * n + extra
    left, right = a.demand, b.demand
    compute = left.compute * repeats + right.compute
    bus = (
        left.hbm * (a.op.hbm - n + extra) / a.op.hbm
        + right.hbm * (b.op.hbm - n) / b.op.hbm
    )
    other = left.other * repeats + right.other
    delay = left.delay + right.delay
    demand = replace(
        matrix.demand,
        compute=compute,
        hbm=bus,
        other=other,
        delay=delay,
        flops=left.flops * repeats + right.flops,
        vector=left.vector * repeats + right.vector,
        vector_ms=left.vector_ms * repeats + right.vector_ms,
        auxiliary=left.auxiliary * repeats + right.auxiliary,
        special=left.special * repeats + right.special,
        subwork=left.subwork or right.subwork,
    )
    op = matrix.op._replace(ms=max(compute, bus, other) + delay, hbm=traffic)
    return replace(
        matrix,
        op=op,
        demand=demand,
        origin=a.origin + b.origin,
        detail=dict(
            **matrix.detail,
            fusion=kind,
            intermediate=n,
            saved_bytes=2 * n - extra,
            registers=regs,
            shared=smem,
            recompute_flops=(repeats - 1) * left.flops,
            vector_repeats=repeats,
        ),
    )


def optimize(steps, resources, policy, stats, phase="prefill"):
    """Shortest path on legal singleton and paired edges of the ordered trace."""
    cfg = policy.fusion
    best = [0.0]
    picks = []
    launch = policy.kernel_us / 1000
    for i, b in enumerate(steps):
        cost = best[-1] + b.op.ms + (launch if b.demand else 0)
        choice = (i, b)
        edge = shared(steps[i - 1], b) if i else None
        if edge:
            stats["fusion_candidates"] += 1
            group = merge(steps[i - 1], b, edge, resources, cfg, policy.buffering)
            if group and best[i - 1] + group.op.ms + launch < cost:
                cost = best[i - 1] + group.op.ms + launch
                choice = (i - 1, group)
        picks.append(choice)
        best.append(cost)
    i = len(steps)
    chosen = []
    while i:
        i, x = picks[i - 1]
        if "fusion" in x.detail:
            stats["fusions"] += 1
            stats["fusion_saved_bytes"] += x.detail["saved_bytes"]
            stats["recompute_flops"] += x.detail["recompute_flops"]
        chosen.append(x)
    return chosen[::-1]
