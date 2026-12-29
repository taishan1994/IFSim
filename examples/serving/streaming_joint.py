"""Synthetic PP, length prediction, migration, preemption and external KV."""

from ifsim import Model, Plan, Request, predict

m = Model(128, 2, 8, 2, 16, 256, 512, 4096)
p = Plan(dp=2, pp=2, cp=2, batch=2)
layers = [
    {"attention": "gqa", "ffn": "dense"},
    {
        "attention": "gdn",
        "ffn": "dense",
        "geometry": {
            "key_heads": 2,
            "value_heads": 2,
            "key_dim": 16,
            "value_dim": 16,
            "conv_kernel": 4,
        },
    },
]
opts = {
    "experiment": {
        "architecture": {"layers": layers},
        "pipeline": {"microbatch_size": 1, "streaming": True},
    },
    "kv_source": Plan(tp=2),
    "cached_tokens": 4,
    "block": 1,
    "cp_algorithm": "auto",
    "cp_chunk_sizes": [2, 4],
    "cuda": {"cuda_graph": True, "graph_pool": "private"},
    "serving": {
        "estimator": "online",
        "initial_output": 2,
        "dp_migration": "balance",
        "copy_overlap": 0.5,
    },
    "scheduling_policy": "priority",
}

req = [
    Request("a", 8, 8),
    Request("b", 8, 1),
    Request("c", 8, 7),
    Request("d", 8, 1),
    Request("e", 8, 2, 0.0004, priority=3),
]
r = predict(
    m,
    p,
    requests=req,
    max_cache_pages=14,
    decode_batch=1,
    decode_history=4,
    decode_steps=3,
    **opts,
)
print("Preemptions / recomputed rows", r.preemptions, r.recomputed_tokens)
print("Background", r.metrics["background"])
print("Imports", r.metrics["reshard"])
print("Runtime migrations", r.metrics["migration"])
print("CP layouts", r.metrics["cp_layout_rounds"])

spec = predict(
    m,
    Plan(pp=2, batch=3),
    prompt=8,
    output=8,
    token_slo={},
    experiment={
        "pipeline": {"batches": [2, 1]},
        "speculation": {
            "k": 2,
            "request_paths": [
                {"acceptance": 0},
                {"acceptance": 1},
                {"accepted": [1, 2, 1]},
            ],
        },
    },
)
print("Verify rounds per request", spec.extensions["speculation"]["rounds"])
print("Token intervals", spec.extensions["tokens"]["intervals"])
