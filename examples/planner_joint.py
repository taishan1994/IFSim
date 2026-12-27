"""Run three synthetic, GPU-free Planner scenarios from the repository root."""

from ifsim import DEVICES, Model, Plan, Request, predict, search

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
stream = predict(
    model,
    Plan(pp=2, batch=2),
    requests=[Request("A", 12, 3), Request("B", 12, 2, 1e-6), Request("C", 6, 1, 2e-6)],
    prefill_chunk_size=6,
    experiment={"pipeline": {"microbatch_size": 1, "streaming": True}},
)
print("Peak in-flight microbatches", stream.metrics["pipeline"]["max_inflight"])

spec = predict(
    model,
    Plan(pp=2, batch=3),
    prompt=8,
    output=8,
    experiment={
        "pipeline": {"batches": [1, 2]},
        "speculation": {"k": 2, "paths": [{"acceptance": 0}, {"acceptance": 1}]},
    },
)
print("Verification rounds per microbatch", spec.extensions["speculation"]["rounds"])

layers = [
    {"attention": "gqa", "ffn": "dense"},
    {
        "attention": "gqa",
        "ffn": "moe",
        "experts": {"experts": 4, "top": 2, "expert_dim": 256},
    },
]
rows = search(
    model,
    8,
    device=DEVICES["b200"],
    batches=[1],
    cp_sizes=[2],
    pp_sizes=[2],
    ep_sizes=[2],
    experiment={"architecture": {"layers": layers}},
    quant="nvfp4",
    moe={},
    prompt=48,
    output=6,
    prefill_chunk_size=16,
    attention_backend="split_kv",
    kv_splits=2,
    exact_decode=True,
    cuda={"cuda_graph": True, "graph_pool": "private", "graph_extra_bytes": 37},
)
print(
    "Private pool bytes per PP stage",
    rows[0].execution["cuda_totals"]["pool_bytes_by_stage"],
)
