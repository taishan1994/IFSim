from ifsim.operators.moe import MoEConfig, expert_routes
from ifsim.operators.latent import latent_cost

# Load the historical submodule before exporting the same-named kernel.
from .attention import AttentionConfig, AttentionCost, attention_cost
from ifsim.hardware.execution import (
    ExecutionProfile,
    Tile,
    Scenario,
    PROFILES,
    gemm_candidates,
)
from ifsim.execution_engine.cuda import CudaConfig
from .serving import ServingConfig
from ifsim.serving.continuous import Request, ContinuousResult
from ifsim.serving.mpc import MPCConfig
from ifsim.serving.traffic import (
    RolePool,
    PDScaling,
    TrafficConfig,
    Tenant,
    Length,
    TrafficResult,
)
from ifsim.serving.stochastic import AgentConfig, Step, Tool
from ifsim.hardware.systems import SYSTEMS, System
from ifsim.operators.precision import (
    PRESETS,
    Quantization,
    quantize,
    dequantize,
    quantized_linear,
)
from .core import H100, Hardware, Work, Estimate, serial_seconds
from .config import DEVICES, WIDTH, Device, Model, Plan
from ifsim.distributed.reshard import reshard_kv
from ifsim.distributed.cache_fabric import CacheTopology
from ifsim.serving.prefix_cache import PrefixCacheConfig, RadixTree
from ifsim.serving.pd import PDConfig, PDResult
from ifsim.serving.elastic import OpenPDResult
from .planner import Memory, Prediction, predict, search
from ifsim.validation.cases import crosscheck
from ifsim.validation.analysis import (
    analyze,
    parameters,
    max_batch,
    scaling,
    sensitivity,
)
from .theory import (
    Topology,
    roofline,
    overlap,
    tiling,
    critical_rows,
    expert_coverage,
    pages,
    pipeline,
    disaggregated,
    speculative,
)
from .blocks import gated_gqa, gdn, lm_head, vocab_parallel_embedding
from ifsim.operators.kernels import (
    rmsnorm,
    l2norm,
    fused_add_rmsnorm,
    gated_rmsnorm,
    activation,
    silu_and_mul,
    sigmoid_and_mul,
    softmax,
    rope,
    fused_qk_norm_rope,
    causal_conv1d,
    gdn_gate,
    recurrent_gated_delta_rule,
    chunk_gated_delta_rule,
    gemm,
    bmm,
    grouped_gemm,
    elementwise,
    reduction,
    memory_op,
    embedding,
    quantization,
    attention,
    topk,
    collective,
    p2p,
)

__all__ = [
    "crosscheck",
    "MPCConfig",
    "RolePool",
    "PDScaling",
    "OpenPDResult",
    "TrafficConfig",
    "Tenant",
    "Length",
    "TrafficResult",
    "AgentConfig",
    "Step",
    "Tool",
    "CacheTopology",
    "PrefixCacheConfig",
    "RadixTree",
    "PDConfig",
    "PDResult",
    "MoEConfig",
    "expert_routes",
    "latent_cost",
    "AttentionConfig",
    "AttentionCost",
    "attention_cost",
    "ExecutionProfile",
    "Tile",
    "Scenario",
    "PROFILES",
    "gemm_candidates",
    "CudaConfig",
    "ServingConfig",
    "Request",
    "ContinuousResult",
    "PRESETS",
    "Quantization",
    "quantize",
    "dequantize",
    "quantized_linear",
    "SYSTEMS",
    "System",
    "gated_gqa",
    "gdn",
    "lm_head",
    "vocab_parallel_embedding",
    "rmsnorm",
    "l2norm",
    "fused_add_rmsnorm",
    "gated_rmsnorm",
    "activation",
    "silu_and_mul",
    "sigmoid_and_mul",
    "softmax",
    "rope",
    "fused_qk_norm_rope",
    "causal_conv1d",
    "gdn_gate",
    "recurrent_gated_delta_rule",
    "chunk_gated_delta_rule",
    "analyze",
    "parameters",
    "max_batch",
    "scaling",
    "sensitivity",
    "Topology",
    "roofline",
    "overlap",
    "tiling",
    "critical_rows",
    "expert_coverage",
    "pages",
    "pipeline",
    "disaggregated",
    "speculative",
    "DEVICES",
    "WIDTH",
    "Device",
    "Model",
    "Plan",
    "Memory",
    "Prediction",
    "predict",
    "search",
    "reshard_kv",
    "H100",
    "Hardware",
    "Work",
    "Estimate",
    "serial_seconds",
    "gemm",
    "bmm",
    "grouped_gemm",
    "elementwise",
    "reduction",
    "memory_op",
    "embedding",
    "quantization",
    "attention",
    "topk",
    "collective",
    "p2p",
]

# Legacy submodules used to be loaded as a side effect of importing the package.
_LEGACY_MODULES = (
    "agent",
    "analysis",
    "attention",
    "blocks",
    "cache_fabric",
    "config",
    "context",
    "context_kv",
    "context_layout",
    "continuous",
    "core",
    "cuda",
    "distributed_sparse",
    "dp_schedule",
    "elastic",
    "ep_schedule",
    "execution",
    "fabric",
    "graph_pool",
    "hybrid_kernels",
    "joint_cache",
    "kernels",
    "latent",
    "moe",
    "mpc",
    "pd",
    "pd_resources",
    "precision",
    "prefix_cache",
    "reshard",
    "residency",
    "role_pool",
    "schedule",
    "sparse",
    "stochastic",
    "systems",
    "theory",
    "traffic",
)


def __getattr__(name):
    if name in _LEGACY_MODULES:
        from importlib import import_module

        return import_module("." + name, __name__)
    raise AttributeError(name)
