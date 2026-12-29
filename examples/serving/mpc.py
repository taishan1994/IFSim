"""Reproduce the Qwen burst comparison from the repository root."""

import json
from dataclasses import replace
from pathlib import Path

from ifsim import DEVICES, Model, Plan, TrafficConfig, predict, search


def read(name):
    return json.loads(Path("examples/serving", name + ".json").read_text(encoding="utf8"))


model = Model.from_hf("examples/models/qwen3.8-27b")
traffic = TrafficConfig(**read("role-traffic"))
policies = read("mpc-policies")
options = {
    "pd": read("role-pd"),
    "prefix_cache": read("role-cache"),
    "device": DEVICES["b200"],
    "prompt": 512,
    "output": 4,
}
limits = {"max_ttft_ms": 150, "max_tpot_ms": 80}

if __name__ == "__main__":
    print("windows risk coverage p99_ms microcost switches infeasible violations")
    for policy in policies:
        r = predict(
            model,
            Plan(batch=2),
            traffic=replace(traffic, role_pool=policy),
            target_ttft_ms=limits["max_ttft_ms"],
            target_tpot_ms=limits["max_tpot_ms"],
            **options,
        )
        s = r.metrics["runs"][0]
        c = r.traffic.role_pool.mpc
        print(
            c.windows,
            c.risk,
            round(s["forecast_errors"][0]["coverage"], 4),
            round(r.metrics["latency_ms"]["p99"], 3),
            round(r.metrics["cost_per_good_request"] * 1e6, 4),
            s["switches"],
            s["mpc_infeasible"],
            s["violations"],
        )
    rows = search(
        model, 3, batches=[2], traffic=traffic, objective="cost", pool_policies=policies, **options, **limits
    )
    print(
        "Feasible policies in cost order:",
        [(r.traffic.role_pool.mpc.windows, r.traffic.role_pool.mpc.risk) for r in rows],
    )
