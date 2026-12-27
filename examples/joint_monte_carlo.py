"""Whole-trace Monte Carlo with burst arrivals and independent tree drafting."""

from ifsim import Model, Plan, Request, predict

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
draft = Model(64, 1, 4, 2, 16, 128, 512, 4096)
requests = [Request(str(i), 12, 12 if i % 2 == 0 else 2) for i in range(12)]
options = {
    "requests": requests,
    "kv_source": Plan(),
    "cached_tokens": 4,
    "block": 2,
    "cuda": {"copy_streams": 2, "dma_engines": 2},
    "serving": {
        "estimator": "online",
        "initial_output": 8,
        "kv_lookahead": 2,
        "max_inflight": 2,
        "dp_migration": "balance",
        "copy_overlap": 1,
        "contention": "full",
        "dma_policy": "fair",
    },
    "experiment": {
        "pipeline": {"microbatch_size": 2, "streaming": True},
        "arrivals": {"process": "burst", "qps": 3000000, "burst_size": 4},
        "speculation": {
            "draft": draft,
            "tree": [2, 4, 4],
            "k": 3,
            "acceptance": [0.8, 0.7, 0.6],
            "seeds": [2, 5, 7, 11, 19],
        },
    },
}
result = predict(model, Plan(dp=2, pp=2, batch=4), **options)
mc = result.metrics["monte_carlo"]
print("Pooled output tokens/s", mc["pooled_tps"], "CI95", mc["ci95"]["output_tps"])
print("Representative seed", mc["trace_seed"])
for run in mc["runs"]:
    print(
        run["seed"],
        max(run["arrival_ms"].values()),
        run["elapsed_ms"],
        run["dma"]["peak_dma"],
        sum(run["rounds"].values()),
    )
