"""Closed-loop Agent sweep with a common seeded trace for all concurrency limits."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from ifsim import DEVICES, AgentConfig, Model, PrefixCacheConfig, Request, search

ROOT = Path(__file__).resolve().parent
cache = PrefixCacheConfig(
    block_tokens=128,
    hbm_bytes=201326592,
    dram_bytes=1073741824,
    topology={},
    gpu_hourly=5,
    policy="online",
    prefetch_policy="online",
)
trace = [
    Request("plan", 512, 2, token_ids=[0] * 512, generated_ids=[1, 2]),
    Request("lookup", 126, 2, parent_id="plan", think_ms=4, token_ids=[2] * 126, generated_ids=[3, 4]),
    Request("end", 126, 2, parent_id="lookup", token_ids=[2] * 126),
]
a = AgentConfig(
    copies=10,
    concurrency=4,
    seeds=list(range(12)),
    steps={
        "lookup": {
            "probability": 0.85,
            "repeat": 0.45,
            "max_iterations": 3,
            "tools": {
                "a": {
                    "delays": [[12, 3], [65, 1]],
                    "failure": 0.15,
                    "retries": 1,
                    "timeout_ms": 40,
                    "backoff_ms": 3,
                    "cost": 0.00001,
                },
                "b": {"delays": [[35, 2], [90, 1]], "failure": 0.1, "cost": 0.00002},
            },
            "quorum": 1,
            "deadline_ms": 75,
        }
    },
)

if __name__ == "__main__":
    for name, obj in [("trace", [asdict(r) for r in trace]), ("cache", asdict(cache)), ("agent", asdict(a))]:
        (ROOT / f"mc-{name}.generated.json").write_text(json.dumps(obj), encoding="utf8")
    rows = search(
        Model.from_hf(ROOT / "qwen3.8-27b"),
        1,
        batches=[8],
        requests=trace,
        device=DEVICES["b200"],
        prefix_cache=cache,
        agent=a,
        task_concurrencies=list(range(1, 9)),
        objective="task_concurrency",
    )
    with (ROOT / "agent-mc.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "concurrency",
                "p95_ms",
                "p99_ms",
                "good_tasks",
                "tasks_s",
                "cost",
                "ci_low",
                "ci_high",
                "p99_low",
                "p99_high",
            ]
        )
        for r in rows:
            m = r.metrics["monte_carlo"]
            writer.writerow(
                [
                    m["concurrency"],
                    m["p95_ms"],
                    m["p99_ms"],
                    m["good_tasks"],
                    m["task_goodput_rps"],
                    m["cost_per_good_task"],
                    *m["ci95"]["task_goodput_rps"],
                    *m["ci95"]["p99_ms"],
                ]
            )
