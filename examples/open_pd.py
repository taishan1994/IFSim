"""Compare elastic PD ratios with paired requests. Keep failed candidates for inspection."""

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from ifsim import (
    DEVICES,
    Model,
    PDConfig,
    Plan,
    PrefixCacheConfig,
    Tenant,
    TrafficConfig,
    predict,
)

ROOT = Path(__file__).resolve().parent
cfg = TrafficConfig(
    qps=80,
    arrivals="burst",
    seeds=(11, 29),
    warmup_ms=1000,
    duration_ms=2000,
    burst_fraction=0.25,
    burst_multiplier=3,
    tenants=(Tenant("chat", share=2, prefix_group="docs"), Tenant("search", prefix_group="docs")),
    scale_interval_ms=50,
    startup_ms=80,
    idle_ms=350,
    storage_gbs=64,
    host_gbs=64,
    min_success=0.95,
    max_drift=0.05,
    timeout_ms=500,
    pd_scaling={"min_p": 1, "min_d": 1, "target_p": 1, "target_d": 2, "warm_blocks": 2},
)
pd = PDConfig(
    prefill_device="b200",
    prefill_plan=Plan(batch=2),
    prefill_instances=1,
    decode_instances=2,
    inventory={"b200": 3},
    prefill_hourly=5,
    decode_hourly=5,
    route_policy="cache_aware",
)
cache = PrefixCacheConfig(
    block_tokens=128,
    hbm_bytes=400 * 1024**2,
    shared_tokens=256,
    topology={"gpus_per_node": 4, "colocate": True, "pcie_gbs": 64},
)
rates = [40, 60, 80, 100, 120]


def sweep():
    model = Model.from_hf(ROOT / "qwen3.8-27b")
    for rate in rates:
        for p in (1, 2):
            row = predict(
                model,
                Plan(batch=4),
                device=DEVICES["b200"],
                prompt=512,
                output=4,
                traffic=replace(cfg, qps=rate),
                prefix_cache=cache,
                pd=replace(pd, prefill_instances=p, decode_instances=3 - p),
                target_ttft_ms=150,
                target_tpot_ms=80,
            )
            m = row.metrics
            yield {
                "qps": rate,
                "P": p,
                "D": 3 - p,
                "good_qps": m["good_qps"],
                "success": m["success_rate"],
                "p95": m["latency_ms"]["p95"],
                "p99": m["latency_ms"]["p99"],
                "hit": m["hit_rate"],
                "cost": m["cost_per_good_request"],
                "stable": m["sustainable"],
                "starts": sum(s["starts"] for s in m["runs"]),
                "migrate_bytes": sum(s["migrate_bytes"] for s in m["runs"]),
                "warm_bytes": sum(s["warm_bytes"] for s in m["runs"]),
            }


if __name__ == "__main__":
    for name, value in [("traffic", cfg), ("pd", pd), ("cache", cache)]:
        (ROOT / f"open-{name}.json").write_text(json.dumps(asdict(value), indent=2) + "\n", encoding="utf8")
    with (ROOT / "open-pd.csv").open("w", encoding="utf8", newline="") as f:
        for i, row in enumerate(sweep()):
            if not i:
                w = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            f.flush()
