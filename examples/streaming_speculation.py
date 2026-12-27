"""Synthetic whole-trace replay. No calibration or GPU required."""

from ifsim import Model, Plan, Request, predict

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
plan = Plan(dp=2, pp=2, batch=4)
requests = [Request(str(i), 12, 15 if i % 2 == 0 else 1) for i in range(8)]
requests.append(Request("late", 16, 7, 0.0009))
options = {
    "requests": requests,
    "kv_source": Plan(),
    "cached_tokens": 4,
    "block": 2,
    "cuda": {"copy_streams": 2, "dma_engines": 2},
    "serving": {
        "estimator": "online",
        "initial_output": 10,
        "kv_lookahead": 2,
        "max_inflight": 2,
        "dp_migration": "balance",
        "copy_overlap": 1,
        "contention": "full",
    },
    "experiment": {
        "pipeline": {"microbatch_size": 2, "streaming": True},
        "speculation": {
            "heads": 2,
            "k": 3,
            "acceptance": [0.8, 0.7, 0.6],
            "seeds": [2, 5, 7, 11, 19],
        },
    },
}
result = predict(model, plan, **options)
mc = result.metrics["monte_carlo"]
print("Pooled output tokens/s", mc["pooled_tps"], "CI95", mc["ci95"]["output_tps"])
print("Representative seed", mc["trace_seed"])
print("PP peak", result.metrics["pipeline"]["max_inflight"])
print("DMA", result.metrics["pipeline"]["dma"])
print("Migrations", result.metrics["migration"])
for run in mc["runs"]:
    print(run["seed"], run["elapsed_ms"], run["rounds"])
