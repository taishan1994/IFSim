"""Explicit per-layer recomposition on the BF16 ideal operator path."""

from collections import Counter
from dataclasses import replace
from math import ceil

from ..blocks import kv_heads, layer, moe
from ..core import dimensions
from ..schedule import Incompatible
from .engine import charge, device


def apply(r, m, o, layers=None):
    p = r.plan
    original = [
        {
            "attention": {"linear_attention": "gdn", "full_attention": "gated"}.get(
                m.layer_types[i] if m.layer_types else "",
                "dsa" if m.index_top else "mla" if m.latent else "gqa",
            ),
            "ffn": "moe" if m.routed(i) else "dense",
        }
        for i in range(m.layers)
    ]
    if layers is None:
        return replace(
            r,
            extensions={
                **r.extensions,
                "architecture": {
                    "layers": original,
                    "stage_parameters": r.stage_parameters,
                    "stage_storage": r.stage_storage,
                    "total_local_parameters": sum(r.stage_parameters),
                },
            },
        )
    if len(layers) != m.layers:
        raise ValueError("expected one specification per layer")
    if (
        p.pp * p.ep * p.prefill_ranks != 1
        or o.get("dtype", "bf16") != "bf16"
        or o.get("kv_dtype", "bf16") != "bf16"
        or any(
            o.get(k)
            for k in [
                "cuda",
                "quant",
                "quant_overrides",
                "moe",
                "cached_tokens",
                "prefix",
                "decode_batch",
                "sliding_window",
            ]
        )
        or o.get("performance_model", "ideal") != "ideal"
        or o.get("attention_backend", "ideal") != "ideal"
    ):
        raise Incompatible("custom layers need single-stage ideal BF16 with private KV")
    prompt = o.get("prompt", 512)
    output = o.get("output", 128)
    if len(r.chunk_report) != 1:
        raise Incompatible("custom layers require one prefill chunk")
    hw = device(o).hardware()

    def build(spec, length, decode):
        if set(spec) - {"attention", "ffn", "geometry", "experts"}:
            raise ValueError("unknown layer field")
        kind = spec["attention"]
        if kind not in ("gqa", "gated", "gdn", "mla", "dsa") or spec["ffn"] not in (
            "dense",
            "moe",
        ):
            raise ValueError("unsupported layer")
        geom = spec.get("geometry", {})
        if set(geom) - {
            "key_heads",
            "value_heads",
            "key_dim",
            "value_dim",
            "conv_kernel",
            "rotary_dim",
            "window",
            "latent",
            "q_rank",
            "nope",
            "rope",
            "value",
            "index_heads",
            "index_dim",
            "index_top",
            "intermediate",
        }:
            raise ValueError("unknown geometry")
        cfg = {
            "layer_types": (),
            "experts": 0,
            "window": 0 if m.layer_types else m.window,
        }
        if kind not in ("mla", "dsa"):
            cfg.update(latent=0, index_top=0)
        if kind == "mla":
            cfg.update(index_top=0)
        cfg.update(geom)
        if (kind in ("gqa", "gated", "gdn") and cfg.get("latent")) or (
            kind != "dsa" and cfg.get("index_top")
        ):
            raise ValueError("attention kind conflicts with geometry")
        z = replace(m, **cfg)
        if kind in ("mla", "dsa") and not z.latent or kind == "dsa" and not z.index_top:
            raise ValueError("missing latent geometry")
        if kind == "gdn":
            dimensions(
                k=z.key_heads,
                v=z.value_heads,
                conv=z.conv_kernel,
                kdim=z.key_dim,
                vdim=z.value_dim,
            )
            if z.value_heads % z.key_heads:
                raise ValueError("invalid recurrent groups")
        if z.intermediate % p.tp:
            raise Incompatible("TP cannot divide FFN")
        tag = {"gdn": "linear_attention", "gated": "full_attention"}.get(kind, False)
        detailed = bool(m.layer_types) or o.get("detailed", False)
        ops = list(
            layer(
                z,
                p,
                tag,
                length,
                decode,
                2,
                2,
                o.get("routing", "maximum"),
                chunk=o.get("gdn_chunk_size") or o.get("chunk", 64),
                detailed=detailed,
                fused=o.get("fused_swiglu", True),
            )
        )
        if spec["ffn"] == "moe":
            ex = spec.get("experts", {})
            if set(ex) - {"experts", "top", "expert_dim", "shared_dim"}:
                raise ValueError("unknown expert geometry")
            routed = replace(
                z,
                **dict({"experts": m.experts, "dense_first": 0, "frequency": 1}, **ex),
            )
            dimensions(experts=routed.experts)
            if routed.expert_dim % p.tp or routed.shared_dim % p.tp:
                raise Incompatible("TP cannot divide expert")
            a = next(i for i, x in enumerate(ops) if x.name == "gate_up")
            b = next(i for i, x in enumerate(ops) if x.name == "ffn_reduce")
            ops[a:b] = moe(
                routed,
                p,
                p.batch * (1 if decode else length),
                2,
                o.get("routing", "maximum"),
                detailed=detailed,
                fused=o.get("fused_swiglu", True),
            )
        names = Counter()
        weights = Counter()
        for op in ops:
            names[op.name] += op.work.on(hw).seconds * 1e3
            weights[op.name] += op.weights
        span = o.get("block", 1)
        rows = (
            ceil(min(prompt + output - 1, z.window or m.context) / span)
            * span
            * p.batch
        )
        width = (
            z.latent + z.rope + z.index_dim if z.latent else 2 * kv_heads(z, p) * z.dim
        )
        kv = (
            sum(op.work.state_bytes for op in ops)
            if kind == "gdn"
            else 2 * rows * width
        )
        return names, weights, kv

    audit = []
    delta = cache = 0
    pre = Counter()
    for old, new in zip(original, layers):
        a, aw, ac = build(old, prompt, False)
        b, bw, bc = build(new, prompt, False)
        pre.update(b)
        pre.subtract(a)
        delta += sum(bw.values()) - sum(aw.values())
        cache += bc - ac
        audit.append(dict(**new, weights=dict(bw), cache_bytes=bc, prefill=dict(b)))

    def difference(step):
        return sum(
            sum(build(y, prompt + step, True)[0].values())
            - sum(build(x, prompt + step, True)[0].values())
            for x, y in zip(original, layers)
            if x != y
        )

    gaps = [difference(i) for i in range(1, output)]
    total = r.stage_parameters[0] + delta
    s = r.stages[0]
    s = replace(s, weights=s.weights + 2 * delta, cache=s.cache + cache)
    out = charge(
        r,
        o,
        "architecture",
        {"layers": audit, "total_local_parameters": total},
        sum(pre.values()),
        sum(gaps) / max(1, len(gaps)),
    )
    return replace(
        out,
        stages=(s,),
        stage_parameters=(total,),
        fits=s.total <= device(o).gib * 2**30,
        stage_storage=({**r.stage_storage[0], "payload": s.weights},),
        decode_intervals=tuple(x + y for x, y in zip(r.decode_intervals, gaps)),
    )
