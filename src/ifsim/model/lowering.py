"""Model-to-kernel lowering metadata for theoretical execution."""

DEFAULTS = {
    "linear_attention": ("gdn_state_read", "gdn_update", "gdn_projection"),
    "full_attention": ("qkv", "flash_attention", "output_projection"),
    "gqa": ("qkv", "gated_gqa", "output_projection"),
    "mla": ("latent_projection", "mla_attention", "output_projection"),
    "dsa": ("index_score", "sparse_attention", "split_kv_reduce"),
    "moe": ("router", "grouped_gemm", "dispatch", "combine"),
    "dense": ("qkv", "attention", "swiglu", "output_projection"),
}


def lower(model, layers=None):
    types = tuple(
        layers
        or getattr(model, "layer_types", ())
        or ("dense",) * getattr(model, "layers", 1)
    )
    rows = []
    for i, kind in enumerate(types):
        key = str(kind).lower()
        ops = DEFAULTS.get(key, DEFAULTS["dense"])
        rows.append(dict(layer=i, kind=key, operators=list(ops), kernel_count=len(ops)))
    return dict(
        layers=rows,
        kernels=sum(r["kernel_count"] for r in rows),
        source="theoretical_registry",
        unresolved=sum(r["kind"] not in DEFAULTS for r in rows),
    )
