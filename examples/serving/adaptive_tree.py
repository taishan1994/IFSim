"""Six GPU joint simulation with synthetic workload distributions."""

from ifsim import Model, Plan, Request, predict

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
draft = Model(64, 1, 4, 2, 16, 128, 512, 4096)
requests = [Request("client", 12, 2)]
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
        "dma_policy": "kernel",
    },
    "experiment": {
        "pipeline": {"microbatch_size": 2, "streaming": True},
        "workload": {
            "length_correlation": 0.6,
            "lag_correlation": 0.5,
            "count": {"uniform": [6, 12]},
            "prompt": {"minimum": 8, "maximum": 32},
            "output": [1, 4, 8, 12],
        },
        "arrivals": {"schedule": [[0, 2000000], [0.002, 5000000]]},
        "speculation": {
            "draft": draft,
            "draft_pool": {
                "workers": 2,
                "min_workers": 1,
                "dynamic_kv": True,
                "shared_gbps": 5,
            },
            "verify_kernel": "sparse",
            "nodes": [
                [0, 0.65],
                [0, 0.3],
                [1, 0.8],
                [1, 0.15],
                [2, 0.5],
                [3, 0.7],
                [5, 0.6],
            ],
            "tree_policy": {"fixed_rows": 30},
            "k": 3,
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
        run["request_count"],
        run["input_tokens"],
        run["output_tokens"],
        max(run["arrival_ms"].values()),
        run["elapsed_ms"],
        run["dma"]["peak_dma"],
        sum(run["rounds"].values()),
    )
