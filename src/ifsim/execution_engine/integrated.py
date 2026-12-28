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
    matrix: bool
    state_bytes: float = 0
    precision: object = None
    history_bytes: float = 0
    auxiliary: float = 0
    special: float = 0
    vector: float = 0
    vector_ms: float = 0
    geometry: tuple | None = None
    subwork: dict | None = None
    addresses: dict | None = None
    owners: tuple = ()


def record(program, op, estimate, compute_us, memory_us, operand_bytes, input_bytes, precision=None, history_bytes=0, geometry=None, subwork=None, addresses=None,owners=()):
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
        op.matrix,
        op.work.state_bytes,
        precision,
        history_bytes,
        op.work.auxiliary_ops,
        sum(v for _, v in op.work.special),
        op.work.flops if not op.matrix else 0,
        compute if not op.matrix else 0,
        geometry,
        subwork,
        addresses,
        owners,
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
            shape=self.op.shape,
            matrix=bool(self.demand and self.demand.matrix),
            ms=self.op.ms,
            hbm_bytes=self.op.hbm,
            local_bytes=self.op.local,
            remote_bytes=self.op.remote,
            origin=self.origin,
            **({"cta": self.op.cta} if self.op.cta else {}),
            **self.detail,
        )


def rank_price(ops, resources, policy, phase, cuda=None):
    """Price each EP rank with the same kernel lowering as the selected rank."""
    from .cuda import Program

    program = Program()
    for op, hardware, est in ops:
        grid = est.get("cta")
        traffic = est["hbm_bytes"] + (grid.get("checkpoint_traffic", 0) if grid else 0)
        if not est["us"]:
            continue
        program.add(op.name, est["us"] / 1000, traffic, shape=op.shape, cta=grid)
        parts = est["resource_us"]
        compute = max(parts[k] for k in ("tensor", "scalar", "sfu"))
        record(program, op, est, compute, parts["hbm"],
               est.get("operand_bytes", 2), est.get("input_bytes"),
               geometry=(op.work, hardware, cuda, est.get("group_rows")) if op.matrix else None)
    steps = [Step(0, 0, k, program.demands[id(k)], (k.name,), {})
             for k in program.blocks[program.key]]
    priced = price_local(steps, resources, policy, Counter(), phase)
    return sum(x.op.ms for x in priced) * 1000


def price_local(steps, resources, policy, stats, phase, inventory=None, cache=None, *, settled=False):
    stats.update(
        fusions=0, fusion_candidates=0, fusion_saved_bytes=0, recompute_flops=0
    )
    if policy.fusion and not settled:
        if policy.fusion.joint or any(x.op.cta and x.demand and x.demand.matrix for x in steps):
            from ifsim.operators.joint import optimize
        else:
            from ifsim.operators.automatic import optimize

        before = sum(x.op.ms for x in steps)
        if policy.fusion.replay_top>1:
            from copy import deepcopy
            def score(path):
                trial=deepcopy(list(path))
                counters=Counter()
                inv=deepcopy(inventory)
                price_local(trial,resources,policy,counters,phase,inv,deepcopy(cache),settled=True)
                if policy.ledger:
                    from .ownership import lower_events
                    lower_events(trial,inv,policy.ledger,counters)
                return sum(x.op.ms for x in trial)
            steps=optimize(steps,resources,policy,stats,phase,scorer=score)
        else:
            steps = optimize(steps, resources, policy, stats, phase)
        stats["fusion_delta_ms"] += sum(x.op.ms for x in steps) - before
    if inventory is not None:
        inventory.build(steps, stats)
    if policy.transactions:
        from ifsim.hardware.traffic import price_traffic

        price_traffic(steps, resources, policy.transactions, stats, phase, cache, policy.access)
    if policy.operators:
        from ifsim.operators.substeps import refine
        refine(steps, resources, policy.operators, stats)
    if policy.buffering:
        from ifsim.hardware.inner_loop import price_pipeline

        price_pipeline(steps, resources, policy.buffering, stats)
    for step in steps:
        if step.demand is not None and policy.kernel_us:
            delta = policy.kernel_us / 1000
            step.op = step.op._replace(ms=step.op.ms + delta)
            stats["setup_ms"] += delta
    if policy.events:
        from .branches import arbitrate

        arbitrate(steps, policy.events, stats, policy)
    return steps


def templates(program, graph, plan, resources, policy, times, work, phase):
    """Fast sum over identical layers. No cross-layer edge or state is allowed."""
    multiplicity = Counter(graph.keys)
    multiplicity.update({"head": 1, "input": 1, "pipeline": plan.pp - 1})
    before = sum(times.values())
    raw = 0.0
    stats = Counter(base_ms=before, original_kernels=0, kernels=0, hbm_bytes=0)
    priced = Counter()
    for key, count in multiplicity.items():
        ops = program.blocks[key]
        if not count or not ops:
            continue
        raw += sum(k.ms for k in ops) * count
        stats["original_kernels"] += len(ops) * count
        steps = [Step(0, 0, k, program.demands.get(id(k)), (k.name,), {}) for k in ops]
        partial = Counter()
        steps = price_local(steps, resources, policy, partial, phase)
        for name, value in partial.items():
            stats[name] += count * value
        stats["kernels"] += count * len(steps)
        for x in steps:
            if x.op.ms < 0 or not isfinite(x.op.ms):
                raise ValueError("invalid integrated price")
            priced[x.op.name] += x.op.ms * count
            stats["hbm_bytes"] += x.op.hbm * count
    if not isclose(before, raw, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("compiled template durations disagree with the phase")
    if policy.network:
        stats.update(wire_bytes=0, flows=0, rounds=0, network_ms=0)
    for name in times:
        times[name] = 0.0
    times.update(priced)
    after = sum(priced.values())
    stats.update(ms=after, delta_ms=after - before)
    from ifsim.planner.pricing import priced as note_pricing
    note_pricing(resources, phase, stats)
    work["local_ms"] = after
    for name, value in stats.items():
        work["integrated_" + name] = value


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
    retain=True,
):
    """Replace, never append to, the corresponding unadjusted kernel prices."""
    if (
        not retain
        and not (policy.fusion and policy.fusion.replay_top>1)
        and not policy.trace
        and not (policy.host and policy.host.feedback == "sync")
        and not policy.tensors
        and not policy.access
        and not policy.ledger
        and not program.cache
        and plan.cards == plan.dp
        and not (policy.transactions and policy.transactions.l2_bytes)
        and not any(k.local or k.remote for ops in program.blocks.values() for k in ops)
    ):
        return templates(program, graph, plan, resources, policy, times, work, phase)
    path = program.expand(graph.keys, plan.pp, graph.depths)
    before = sum(times.values())
    if not isclose(before, sum(k.ms for _, _, k in path), rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("compiled kernel durations disagree with the phase")
    steps = [
        Step(stage, layer, k, program.demands.get(id(k)), (k.name,), {})
        for stage, layer, k in path
    ]
    stats = Counter(base_ms=before, original_kernels=len(steps))
    inventory = None
    if policy.tensors:
        from ifsim.model.inventory import Inventory
        inventory = Inventory(graph, plan, policy.tensors)
    steps = price_local(steps, resources, policy, stats, phase, inventory, program.cache)
    if stats.get("joint_launches"):
        grids = [x.op.cta for x in steps if x.op.cta]
        for name, field in (("cta_blocks", "blocks"), ("cta_waves", "waves"),
                            ("sm_preemptions", "preemptions"), ("checkpoint_traffic", "checkpoint_traffic")):
            work[name] = sum(g.get(field, 0) for g in grids)
        work["sm_delay_ms"] = sum(g["delay_us"] for g in grids) / 1000
        work["checkpoint_bytes"] = max((g["checkpoint_bytes"] for g in grids), default=0)
        work["gemm_padded_flops"] = sum((x.demand.estimate or {}).get("padded_flops", 0)
                                       for x in steps if x.demand and x.demand.matrix)
    if program.exchanges or program.rings:
        from .overlap import reconcile
        reconcile(steps, program, work, stats, policy)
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
    if policy.host and policy.host.feedback == "sync":
        from ifsim.model.feedback import append
        append(steps, graph, plan, resources, policy, stats)
    events = None
    if policy.ledger:
        from .ownership import lower_events
        events = lower_events(steps, inventory, policy.ledger, stats)
    if policy.arena and policy.arena.mode != "legacy":
        from .calendar import lifetime
        lifetime(steps, inventory.table, policy.arena, stats)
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
    from ifsim.planner.pricing import priced as note_pricing
    note_pricing(resources, phase, stats)
    work["local_ms"] = local
    for name, value in stats.items():
        work["integrated_" + name] = value
    program.settled = [(x.stage, x.layer, x.op) for x in steps if x.op.ms > 0]
    if policy.trace or policy.ledger:
        program.breakdown = dict(
            phase=phase, summary=dict(stats), kernels=[s.trace() for s in steps],
            **({"ledger": events} if events else {}),
            **({"tensors": inventory.table} if inventory else {})
        )
