"""Compile layer descriptions into native Planner shapes."""

from dataclasses import replace

from ifsim.hardware.core import dimensions
from ifsim.serving.schedule import Incompatible


def apply(r, m, o, layers=None):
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
    return r


def serving_layers(model,plan,options):
    specs=options.get("_layers")
    return compile_layers(model,plan,specs) if specs is not None else None


def compile_layers(m, p, layers):
    if len(layers) != m.layers:
        raise ValueError("expected one specification per layer")

    def build(spec):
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
        if kind == "gdn" and (z.key_heads % p.tp or z.value_heads % p.tp):
            raise Incompatible("GDN heads must divide TP")
        if kind == "gated" and (
            not z.rotary_dim or z.rotary_dim % 2 or z.rotary_dim > z.dim
        ):
            raise ValueError("gated layer needs rotary_dim")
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
            if routed.experts % p.ep:
                raise Incompatible("experts must divide EP")
            z = routed
        elif spec.get("experts"):
            raise ValueError("dense layer cannot specify experts")
        return z, tag

    compiled = [build(spec) for spec in layers]
    if p.ep > 1 and not any(z.experts for z, _ in compiled):
        raise Incompatible("EP requires routed layers")
    return compiled
