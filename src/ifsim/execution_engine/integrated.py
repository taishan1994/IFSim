"""Lower a priced layer program into the single bill used by all schedulers."""

from collections import Counter
from dataclasses import dataclass
from math import isclose, isfinite
from .cuda import Kernel


@dataclass(frozen=True)
class Demand:
    """One unshared kernel, in milliseconds. Includes the actual tile decision."""

    compute: float
    hbm: float
    other: float
    delay: float
    estimate: dict | None
    operand_bytes: float
    input_bytes: float | None
    scalar: bool
    flops: float
    logical: float


def record(program, op, estimate, compute_us, memory_us, operand_bytes, input_bytes):
    kernel = program.blocks[program.key][-1]
    parts = estimate["resource_us"] if estimate else {}
    bus = parts.get("hbm", memory_us) / 1000
    compute = compute_us / 1000
    other = (
        max(
            (
                v
                for k, v in parts.items()
                if k not in ("tensor", "scalar", "sfu", "hbm")
            ),
            default=0,
        )
        / 1000
    )
    delay = max(0, kernel.ms - max(bus, compute, other))
    program.demands[id(kernel)] = Demand(
        compute,
        bus,
        other,
        delay,
        estimate,
        operand_bytes,
        input_bytes,
        op.work.scalar,
        op.work.flops,
        op.work.hbm_bytes,
    )


@dataclass
class Step:
    stage: int
    layer: int
    op: Kernel
    demand: Demand | None
    origin: tuple
    detail: dict

    def trace(self):
        return dict(
            stage=self.stage,
            layer=self.layer,
            name=self.op.name,
            ms=self.op.ms,
            hbm_bytes=self.op.hbm,
            local_bytes=self.op.local,
            remote_bytes=self.op.remote,
            origin=self.origin,
            **self.detail,
        )


def lower(
    program,
    graph,
    plan,
    resources,
    policy,
    times,
    work,
    *,
    topology,
    phase,
    grouped=False,
):
    """Replace, never append to, the corresponding unadjusted kernel prices."""
    path = program.expand(graph.keys, plan.pp, graph.depths)
    before = sum(times.values())
    if not isclose(before, sum(k.ms for _, _, k in path), rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("compiled kernel durations disagree with the phase")
    steps = [
        Step(stage, layer, k, program.demands.get(id(k)), (k.name,), {})
        for stage, layer, k in path
    ]
    stats = Counter(base_ms=before, original_kernels=len(steps))
    stats.update(
        fusions=0, fusion_candidates=0, fusion_saved_bytes=0, recompute_flops=0
    )
    if policy.fusion:
        from ifsim.operators.automatic import optimize

        steps = optimize(steps, resources, policy, stats)
    if policy.transactions:
        from ifsim.hardware.traffic import price_traffic

        price_traffic(steps, resources, policy.transactions, stats, phase)
    if policy.buffering:
        from ifsim.hardware.inner_loop import price_pipeline

        price_pipeline(steps, resources, policy.buffering, stats)
    # Price in the order of the actual PP layout, never in template order.
    for step in steps:
        if step.demand is not None and policy.kernel_us:
            delta = policy.kernel_us / 1000
            step.op = step.op._replace(ms=step.op.ms + delta)
            stats["setup_ms"] += delta
    if policy.events:
        from .branches import arbitrate

        arbitrate(steps, policy.events, stats, policy)
    if policy.network:
        from ifsim.distributed.physical import route

        route(
            steps,
            program,
            plan,
            topology,
            resources.compute().link / 1e9,
            policy.network,
            stats,
            work,
            grouped,
        )
    # Preserve split intra/inter names and CUDA submission ownership.
    settled = Counter()
    local = 0.0
    for step in steps:
        k = step.op
        if k.ms < 0 or not isfinite(k.ms):
            raise ValueError("invalid integrated price")
        if k.local or k.remote:
            if topology and k.name + ".intra" in times:
                a = k.local / resources.compute().link
                b = k.remote / topology.network_rate(plan)
                share = a / (a + b)
                settled[k.name + ".intra"] += k.ms * share
                settled[k.name + ".inter"] += k.ms * (1 - share)
            else:
                settled[k.name] += k.ms
        else:
            local += k.ms
            settled[k.name] += k.ms
    for name in times:
        times[name] = 0.0
    times.update(settled)
    after = sum(settled.values())
    stats.update(
        kernels=len(steps),
        ms=after,
        delta_ms=after - before,
        hbm_bytes=sum(x.op.hbm for x in steps),
    )
    work["local_ms"] = local
    for name, value in stats.items():
        work["integrated_" + name] = value
    program.settled = [(x.stage, x.layer, x.op) for x in steps if x.op.ms > 0]
    if policy.trace:
        program.breakdown = dict(
            phase=phase, summary=dict(stats), kernels=[s.trace() for s in steps]
        )
