"""Price simultaneous multi-token projections by actual rows per active head."""

from dataclasses import replace
from math import ceil
from ifsim.operators.blocks import linear
from ifsim.execution_engine.auxiliary import quote


def projection(shape, model, plan, resources, policy):
    groups = tuple(n for n in shape if n)
    if not groups:
        return dict(ms=0, hbm_bytes=0, rows=(), kernels=0)
    op = linear(
        "draft_projection",
        sum(groups),
        model.hidden,
        ceil(model.vocab / plan.tp),
        2,
        len(groups),
        len(groups),
    )
    if len(groups) > 1:
        op = replace(op, shape=op.shape + (groups,))
    return dict(quote([(0, op)], resources, policy, "decode"), rows=groups)


def runs(widths, depth, heads, batch):
    return [
        tuple(batch * w for w in widths[i : min(depth, i + heads)])
        for i in range(0, depth, heads)
    ]


def residency(out, options, model, heads, draft, peaks):
    """Keep verifier history peaks, proposal weights and scratch on their own stage."""
    from ifsim.execution_engine.accounting import device
    from ifsim.execution_engine.reservation import reprice

    stages = []
    weights = []
    for i, base in enumerate(out.stages):
        cache = max(base.cache, peaks[i][0])
        activation = max(base.activation, peaks[i][1])
        pool = max(base.graph_pool, peaks[i][2])
        if draft:
            aux = draft.stages[i]
            add = aux.weights
            cache += aux.cache
            pool += aux.graph_pool
            activation = max(activation, aux.activation)
        elif i == out.plan.pp - 1:
            add = 2 * heads * model.hidden * ceil(model.vocab / out.plan.tp)
        else:
            add = 0
        weights.append(add)
        stages.append(
            replace(
                base,
                weights=base.weights + add,
                cache=cache,
                activation=activation,
                graph_pool=pool,
            )
        )
    out.extensions["speculation"]["stage_proposal_weights"] = weights
    r = reprice(out, stages)
    return replace(r, fits=r.fits and r.peak.total <= device(options).gib * 2**30)


def remember(peaks, result, target=True):
    for i, m in enumerate(result.stages):
        if target:
            peaks[i][0] = max(peaks[i][0], m.cache)
        peaks[i][1] = max(peaks[i][1], m.activation)
        peaks[i][2] = max(peaks[i][2], m.graph_pool)
