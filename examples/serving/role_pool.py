"""Compare three B200 groups under the same synthetic burst trace."""

from ifsim import (
    DEVICES,
    Model,
    PDConfig,
    Plan,
    PrefixCacheConfig,
    RolePool,
    Tenant,
    TrafficConfig,
    search,
)

m = Model.from_hf("examples/models/qwen3.8-27b")
cfg = TrafficConfig(
    qps=60,
    seeds=[11],
    duration_ms=500,
    warmup_ms=250,
    arrivals="burst",
    scale_interval_ms=50,
    idle_ms=100,
    burst_period_ms=300,
    startup_ms=5,
    storage_gbs=1000,
    host_gbs=1000,
    min_success=0.8,
    max_drift=0.3,
    tenants=(Tenant("alpha", prefix_group="shared"), Tenant("beta", prefix_group="shared")),
    gpu_hourly=5,
)
pd = PDConfig(
    prefill_device="b200",
    prefill_plan=Plan(batch=2),
    prefill_instances=1,
    decode_instances=1,
    route_policy="cache_aware",
    inventory={"b200": 3},
)
cache = PrefixCacheConfig(
    block_tokens=128,
    hbm_bytes=400 * 1024**2,
    shared_tokens=256,
    topology={"gpus_per_node": 4, "colocate": True},
)
opts = {
    "pd": pd,
    "traffic": cfg,
    "prompt": 512,
    "output": 4,
    "prefix_cache": cache,
    "device": DEVICES["b200"],
}
policies = [RolePool(initial=s, mode="static") for s in ("HHH", "PPD", "PDD")] + [
    RolePool(initial="HHH", switch_ms=2, forecast_ms=t) for t in (0, 50)
]
print("initial mode forecast_ms good_qps p99_ms microcost switches loaded_B reused_B peak_cards final")
rows = search(m, 3, batches=[2], objective="cost", pool_policies=policies, **opts)
for r in rows:
    c = r.traffic.role_pool
    a = r.metrics
    s = a["runs"][0]
    print(
        c.initial,
        c.mode,
        c.forecast_ms,
        round(a["good_qps"], 2),
        round(a["latency_ms"]["p99"], 3),
        round(a["cost_per_good_request"] * 1e6, 4),
        s["switches"],
        s["load_bytes"],
        s["reused_bytes"],
        s["peak_cards"],
        s["final_roles"],
    )
print("Rejected candidates:", len(policies) - len(rows))
