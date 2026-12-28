"""Public deployment prediction and optimization API."""

from .evaluate import (
    GIB,
    Memory,
    Prediction,
    Incompatible,
    validate,
    memory,
    kv_row_width,
    cache_conversion,
    predict,
)
from .optimization import search

Prediction.__module__ = __name__
__all__ = [
    "predict",
    "search",
    "Prediction",
    "Memory",
    "Incompatible",
    "GIB",
    "validate",
    "memory",
    "kv_row_width",
    "cache_conversion",
]

# Keep explicit legacy imports without pulling policy implementations into this facade.
_LEGACY = {
    "FUSION_MODES": ("sparse", "FUSION_MODES"),
    "causal_count": ("sparse", "causal_count"),
    "MoEConfig": ("moe", "MoEConfig"),
    "grouped_cost": ("moe", "grouped_cost"),
    "latent_cost": ("latent", "latent_cost"),
    "AttentionConfig": ("attention", "AttentionConfig"),
    "attention_cost": ("attention", "attention_cost"),
    "local_splits": ("attention", "local_splits"),
    "nested_workspace": ("attention", "nested_workspace"),
    "causal_conv1d": ("hybrid_kernels", "causal_conv1d"),
    "chunk_gated_delta_rule": ("hybrid_kernels", "chunk_gated_delta_rule"),
    "Op": ("operators.blocks", "Op"),
    "kv_heads": ("operators.blocks", "kv_heads"),
    "layer": ("operators.blocks", "layer"),
    "packed_layer": ("operators.blocks", "packed_layer"),
    "lm_head": ("operators.blocks", "lm_head"),
    "vocab_parallel_embedding": ("operators.blocks", "vocab_parallel_embedding"),
    "simulate": ("continuous", "simulate"),
    "reshard_kv": ("reshard", "reshard_kv"),
    "search_cache": ("prefix_cache", "search_cache"),
    "simulate_agent": ("stochastic", "simulate"),
    "simulate_traffic": ("traffic", "simulate"),
    "search_traffic": ("traffic", "search_traffic"),
    "ROUND_ENGINE": ("pd", "ROUND_ENGINE"),
    "KERNEL_ENGINE": ("pd", "KERNEL_ENGINE"),
    "run_pd": ("pd", "run_pd"),
    "search_pd": ("pd", "search_pd"),
    "sharded_ops": ("context_kv", "sharded_ops"),
    "ALGORITHMS": ("context_layout", "ALGORITHMS"),
    "hidden_ms": ("context_layout", "hidden_ms"),
    "context_ops": ("context", "context_ops"),
    "split_dense": ("context", "split_dense"),
    "validate_context": ("context", "validate_context"),
    "CudaConfig": ("cuda", "CudaConfig"),
    "Program": ("cuda", "Program"),
    "ordered": ("cuda", "ordered"),
    "signature": ("cuda", "signature"),
    "submission": ("cuda", "submission"),
    "Fabric": ("fabric", "Fabric"),
    "GraphPool": ("graph_pool", "GraphPool"),
    "attention_grid": ("residency", "attention_grid"),
    "ServingConfig": ("serving", "ServingConfig"),
    "DEVICES": ("config", "DEVICES"),
    "WIDTH": ("config", "WIDTH"),
    "Device": ("config", "Device"),
    "Model": ("config", "Model"),
    "Plan": ("config", "Plan"),
    "Work": ("core", "Work"),
    "dimensions": ("core", "dimensions"),
    "Scenario": ("execution", "Scenario"),
    "kernel_cost": ("execution", "kernel_cost"),
    "resolve_execution": ("execution", "resolve_execution"),
    "rmsnorm": ("kernels", "rmsnorm"),
    "p2p": ("kernels", "p2p"),
    "Topology": ("theory", "Topology"),
    "DEFAULT_MAX_NUM_BATCHED_TOKENS": ("schedule", "DEFAULT_MAX_NUM_BATCHED_TOKENS"),
    "Round": ("schedule", "Round"),
    "schedule": ("schedule", "schedule"),
    "extended_predict": ("extensions", "extended_predict"),
    "extended_search": ("extensions", "extended_search"),
    "compare_sensitivity": ("planner.sensitivity", "compare"),
    "require_evidence": ("planner.evidence_api", "require"),
    "policy": ("precision", "policy"),
    "quantized_linear": ("precision", "quantized_linear"),
    "kv_width": ("precision", "kv_width"),
}


def __getattr__(name):
    if name not in _LEGACY:
        raise AttributeError(name)
    from importlib import import_module

    module, symbol = _LEGACY[name]
    return getattr(import_module("ifsim." + module), symbol)
