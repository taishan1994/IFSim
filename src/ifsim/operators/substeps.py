"""Analytical, dependent service within a single operator launch."""

from dataclasses import replace
from math import ceil, log2


def delta(batch, seq, heads, key, value, chunk, *, recurrent=False):
    bh = batch * heads
    if recurrent:
        cell = bh * key * value
        return dict(rows=batch, state_bytes=4*cell, logical_flops=7*cell, padding_flops=0,
                    steps=1, parts=(("decay", cell), ("predict", 2*cell),
                                    ("update", 2*cell), ("readout", 2*cell)))
    def counts(c):
        return (4*c*c*key + 2*c*c*value, c*(c-1)*(key+value),
                2*c*key*value, 4*c*key*value)
    full, tail = divmod(seq, chunk)
    blocks = full + bool(tail)
    issued = tuple(v*blocks*bh for v in counts(chunk))
    logical = bh*(full*sum(counts(chunk)) + sum(counts(tail)))
    return dict(rows=batch*seq, steps=blocks, tail=tail, state_bytes=4*bh*key*value,
                logical_flops=logical, padding_flops=sum(issued)-logical,
                parts=tuple(zip(("intra", "triangular_solve", "state_read", "state_update"), issued)))


def describe(op, m, p, chunk, span, info=None, hybrid=False):
    """Return dependent work, not an additional copy of the original FLOPs."""
    batch, length, decode, history = span
    w = op.work
    name = op.name
    special = dict(w.special)
    if name in ("delta_chunk", "delta_step"):
        spec = delta(batch, length, m.value_heads//p.tp, m.key_dim, m.value_dim, chunk,
                     recurrent=name == "delta_step")
        if abs(sum(v for _, v in spec["parts"]) - w.flops) > 1e-5:
            raise ValueError("GDN block decomposition disagrees with kernel")
        spec.update(initial=bool(history or decode), special=special, chunk=chunk,
                    chain_depth=1 if decode else spec["steps"] * chunk)
        return spec
    if name == "attention" and not m.latent:
        meta = info or {}
        pairs = meta.get("pairs", w.flops/(4*m.dim))
        rows = min(pairs, batch * (1 if decode else length) * m.heads//p.tp)
        scalar = meta.get("scalar_ops", 4*pairs + rows*m.dim)
        return dict(rows=rows, pairs=pairs, parts=(("qk", w.flops/2), ("softmax", scalar),
                    ("pv", w.flops/2)), reductions=2, columns=ceil(pairs/max(1, rows)),
                    special=special or {"exp": pairs, "reciprocal": rows},
                    online=bool(meta.get("online_updates")))
    if hybrid:
        rows=batch*(1 if decode else length)
        if name in ("mla_prefill","mla_decode","tree_attention"):
            left=(m.latent+m.rope if name=="mla_decode" else
                  m.nope+m.rope if m.latent else m.dim)
            right=m.latent if name=="mla_decode" else m.value if m.latent else m.dim
            issued=w.flops/(2*(left+right))
            pairs=special.get("exp",issued)
            groups=special.get("reciprocal",rows*m.heads//p.tp)
            return dict(rows=groups,pairs=pairs,reductions=2,columns=ceil(pairs/max(1,groups)),
                        special=special or {"exp":pairs,"reciprocal":groups},
                        parts=(("qk",2*left*issued),("softmax",4*pairs),("pv",2*right*issued)))
        if name in ("index_topk","split_kv_reduce","sigmoid_mul") or "quant" in name:
            reductions=int(name in ("index_topk","split_kv_reduce"))
            return dict(rows=rows,reductions=reductions,columns=(info or {}).get("splits",length),
                        parts=((name,w.flops),),special=special)
    if not w.scalar or not (special or "norm" in name):
        return
    rows = special.get("rsqrt", 0)
    parts = [(name, w.flops)]
    cols = 1
    if rows:
        cols = (m.dim if name == "qk_norm_rope" else m.value_dim if name == "gated_norm"
                else m.key_dim if name == "qk_l2" else m.hidden)
        square = rows * (2*cols-1)
        rotation = 3*rows*m.rotary_dim if name == "qk_norm_rope" else 0
        parts = [("sum_squares", square), ("scale_and_gate", w.flops-square-rotation)]
        if rotation:
            parts.append(("rope", rotation))
    return dict(rows=rows, reductions=int(bool(rows)), columns=cols, parts=parts, special=special)


def refine(steps, resources, config, stats):
    hw = resources.compute()
    scalar = hw.scalar * (resources.scenario.scalar_efficiency if resources.scenario else 1)
    tensor = hw.tensor * (resources.scenario.tensor_efficiency if resources.scenario else 1)
    solve = config.solve_gops*1e9 if config.solve_gops else scalar
    sfu = config.sfu_gops or (resources.profile.sfu_gops if resources.profile else None)
    for x in steps:
        d = x.demand
        if not d or not d.subwork:
            continue
        desc = d.subwork
        items = []
        repeat = x.detail.get("vector_repeats", 1)
        for kind, ops in desc["parts"]:
            ops *= repeat
            rate = (solve if kind == "triangular_solve" else tensor if kind in
                    ("intra", "state_read", "state_update", "qk", "pv") else scalar)
            items.append(dict(kind=kind, flops=ops, ms=1000*ops/rate))
        count = repeat * sum(n for k, n in desc["special"].items() if k != "compare")
        if count and sfu:
            items.append(dict(kind="special", count=count, ms=count/(sfu*1e6)))
        depth = desc.get("reductions", 0) * ceil(log2(max(1, desc.get("columns", 1))))
        barrier = (repeat*depth*config.reduction_ns + max(0, desc.get("chain_depth", 1)-1)*config.barrier_ns)/1e6
        if barrier:
            items.append(dict(kind="barrier", depth=depth, ms=barrier))
        time = sum(item["ms"] for item in items)
        if "pairs" in desc:
            # Preserve tiled/saturation bounds; never append a second softmax.
            time = max(d.compute, time)
        if d.matrix:
            time += max(0., d.compute - d.vector_ms)
        sync=max(0,len(items)-1)*config.dependency_ns/1e6
        if config.hybrid or sync:
            for index,item in enumerate(items):
                item.update(id=index,deps=[index-1] if index else [])
            x.detail["dependency_ms"]=sync
            stats["dependency_ms"]+=sync
            time=max(time,d.compute)
        estimate = max(time, d.hbm, d.other) + d.delay + sync
        stats.update(operators_delta_ms=estimate-x.op.ms, operator_kernels=1,
                     reduction_depth=depth, gdn_padded_flops=desc.get("padding_flops", 0),
                     gdn_logical_flops=desc.get("logical_flops", 0),
                     special_ops=count)
        x.op = x.op._replace(ms=estimate)
        x.demand = replace(d, compute=time,delay=d.delay+sync,
                           vector_ms=sum(e["ms"] for e in items) if d.matrix else d.vector_ms)
        x.detail.update(substeps=items, operator=desc, special_gops=sfu, reduction_depth=depth)
