"""Compatibility imports for ifsim.operators.blocks."""

from .operators.blocks import (
    Op,
    linear,
    swiglu,
    moe,
    dsa,
    mla,
    kv_heads,
    vocab_parallel_embedding,
    lm_head,
    attention_rows,
    gated_gqa,
    gdn,
    layer_groups,
    layer,
    packed_layer,
)

__all__ = [
    "Op",
    "linear",
    "swiglu",
    "moe",
    "dsa",
    "mla",
    "kv_heads",
    "vocab_parallel_embedding",
    "lm_head",
    "attention_rows",
    "gated_gqa",
    "gdn",
    "layer_groups",
    "layer",
    "packed_layer",
]
