"""Small analytical stress case: overlapping tool branches, multi-tenant KV and pool resizing."""

from dataclasses import replace

from ifsim import (
    AgentConfig,
    Model,
    PDConfig,
    PDScaling,
    Plan,
    PrefixCacheConfig,
    Request,
    Step,
    Tenant,
    Tool,
    TrafficConfig,
    predict,
)

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
template = [
    Request("plan", 16, 2, token_ids=[1] * 16, generated_ids=[2, 3]),
    Request("a", 6, 6, parent_id="plan", token_ids=[4] * 6, generated_ids=[5] * 6),
    Request("b", 6, 6, parent_id="plan", token_ids=[6] * 6, generated_ids=[7] * 6),
    Request("reply", 4, 32, parent_ids=["a", "b"], token_ids=[8] * 4),
]
agent = AgentConfig(steps={"a": Step(tools={"lookup": Tool([[0.001, 2], [0.005, 1]])})})
traffic = TrafficConfig(
    qps=120000,
    duration_ms=0.18,
    warmup_ms=0,
    seeds=[11],
    arrivals="burst",
    burst_period_ms=0.06,
    burst_fraction=0.1,
    burst_multiplier=80,
    scale_interval_ms=0.0005,
    idle_ms=0,
    startup_ms=0.001,
    storage_gbs=256,
    host_gbs=256,
    gpu_hourly=3,
    pd_scaling=PDScaling(target_p=1, target_d=4, warm_blocks=2),
    tenants=[Tenant("a"), Tenant("b")],
)
pd = PDConfig(
    prefill_device="h100",
    prefill_plan=Plan(batch=2),
    prefill_instances=2,
    decode_instances=2,
    route_policy="cache_aware",
)
cache = PrefixCacheConfig(block_tokens=8, hbm_bytes=65536, topology={}, trace=True)


def replay(shared):
    users = tuple(replace(t, prefix_group="docs" if shared else None) for t in traffic.tenants)
    return predict(
        model,
        Plan(batch=4),
        pd=pd,
        prefix_cache=cache,
        agent=agent,
        requests=template,
        traffic=replace(traffic, tenants=users),
    )


if __name__ == "__main__":
    for share in (False, True):
        r = replay(share)
        s = r.metrics["runs"][0]
        print(
            {
                "shared": share,
                "tasks": len(r.tasks),
                "nodes": len(r.requests),
                "hit": r.metrics["hit_rate"],
                "warm": s["warm_bytes"],
                "handoff": s["handoff_bytes"],
                "migrate": s["migrate_bytes"],
            }
        )
