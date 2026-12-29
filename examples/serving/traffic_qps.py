"""Open-loop Qwen3.8-27B capacity study; all prices and SLOs are illustrative."""

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from ifsim import DEVICES, Length, Model, Plan, Tenant, TrafficConfig, predict

ROOT = Path(__file__).resolve().parent
base = TrafficConfig(
    qps=100,
    seeds=(11, 29, 47),
    duration_ms=6000,
    warmup_ms=2000,
    tenants=(
        Tenant(
            "chat",
            share=3,
            weight=2,
            priority=1,
            reserved=1,
            prompt=Length(32, 256),
            output=Length(2, 8),
            min_success=0.95,
        ),
        Tenant("batch", share=1, prompt=Length(64, 512), output=Length(2, 16)),
    ),
    max_queue=48,
    shed_at=32,
    timeout_ms=300,
    min_success=0.95,
    max_loss=0.01,
    max_drift=0.03,
    gpu_hourly=5,
    scale_interval_ms=100,
    idle_ms=400,
    startup_ms=150,
    storage_gbs=64,
)
rates = (40, 60, 80, 100, 120, 140, 160, 180, 200)


def sweep():
    model = Model.from_hf(ROOT / "qwen3.8-27b")
    for name, cfg in [
        ("poisson", base),
        ("burst", replace(base, arrivals="burst")),
        ("elastic", replace(base, arrivals="burst", max_replicas=2, target_slots=3)),
    ]:
        for rate in rates:
            r = predict(
                model,
                Plan(batch=4),
                device=DEVICES["b200"],
                traffic=replace(cfg, qps=rate),
                target_ttft_ms=150,
                target_tpot_ms=80,
            )
            m = r.metrics
            yield [
                name,
                rate,
                round(m["offered_qps"], 3),
                round(m["completed_qps"], 3),
                round(m["good_qps"], 3),
                round(m["input_tps"], 3),
                round(m["output_tps"], 3),
                round(m["mean_queue"], 3),
                round(m["success_rate"], 5),
                m["sustainable"],
                "|".join(sorted({v for x in m["runs"] for v in x["violations"]})),
                sum(x["starts"] for x in m["runs"]),
                round(m["cost_per_good_request"], 9),
            ]


if __name__ == "__main__":
    (ROOT / "traffic.json").write_text(json.dumps(asdict(base), indent=2) + "\n", encoding="utf8")
    with (ROOT / "traffic-qps.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "mode",
                "qps",
                "offered",
                "completed",
                "good",
                "input_tps",
                "output_tps",
                "queue",
                "success",
                "sustainable",
                "violations",
                "starts",
                "cost_per_good",
            ]
        )
        w.writerows(sweep())
