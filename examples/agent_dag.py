"""Compare cache policies and P/D placement on a fixed fork/join workload."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from ifsim import DEVICES, Model, Request, search

ROOT = Path(__file__).resolve().parent


def workload():
    for i in range(3):
        key = f"t{i}-"
        yield Request(
            key + "plan",
            1024,
            17,
            arrival_ms=i * 180,
            token_ids=list(range(1024)),
            generated_ids=list(range(17)),
            task_budget_ms=1000,
        )
        for name, t in [("a", 11), ("b", 12)]:
            yield Request(
                key + name,
                239,
                9,
                parent_id=key + "plan",
                token_ids=[t] * 239,
                generated_ids=[t + 10] * 9,
                think_ms=2,
            )
        yield Request(
            key + "reply",
            247,
            16,
            parent_ids=[key + "a", key + "b"],
            token_ids=[40] * 247,
            context_limit=1296,
            keep_first=768,
            tool_seed=152,
            tool_delays={key + "a": [[25, 3], [120, 1]], key + "b": [[60, 1], [160, 1]]},
        )


def compare():
    m = Model.from_hf(ROOT / "qwen3.8-27b")
    requests = list(workload())
    pd = {"prefill_device": "b200", "prefill_hourly": 5, "decode_hourly": 3, "route_policy": "cache_aware"}
    common = {
        "block_tokens": 256,
        "hbm_bytes": 402653184,
        "dram_bytes": 1073741824,
        "topology": {"gpus_per_node": 2, "pcie_gbs": 16, "rdma_gbs": 25},
        "read_policy": "fastest",
    }
    configs = [
        dict(common, policy=p, prefetch_policy=f)
        for p, f in [("lru", "slack"), ("future", "slack"), ("future", "future")]
    ]
    for label, obj in [("requests", [asdict(r) for r in requests]), ("pd", pd), ("configs", configs)]:
        (ROOT / f"dag-{label}.generated.json").write_text(json.dumps(obj), encoding="utf8")
    rows = search(
        m,
        3,
        device=DEVICES["h200"],
        pd=pd,
        cache_configs=configs,
        batches=[3],
        requests=requests,
        prefill_chunk_size=256,
        objective="task_goodput",
        max_task_ms=1500,
        max_cost_per_task=0.01,
    )
    for r in rows:
        x = r.metrics
        c = x["prefix_cache"]
        yield {
            "P": x["prefill_cards"],
            "D": x["decode_cards"],
            "policy": c["config"]["policy"],
            "prefetch": c["config"]["prefetch_policy"],
            "warmed": c["prefetch_blocks"],
            "good": x["good_tasks"],
            "p95_ms": x["task_latency_ms"]["p95"],
            "tasks_s": x["task_goodput_rps"],
            "cost_per_good_task": x["cost_per_good_task"],
        }


if __name__ == "__main__":
    rows = list(compare())
    with (ROOT / "agent-dag.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
