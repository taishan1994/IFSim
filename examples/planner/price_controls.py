"""Paired positive and negative controls for end-to-end theoretical prices.

The numbers are synthetic. A row is four calls to the public Planner: low and
high settings, first on an eligible workload and then with the trigger absent.
"""

import argparse
import csv
from dataclasses import replace
from math import isclose, isfinite
from pathlib import Path

import ifsim as s


B = s.DEVICES["b200"]
M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
Q = replace(
    s.Model.from_hf(Path(__file__).parents[1] / "models" / "qwen3.8-27b"),
    layers=2,
    layer_types=("linear_attention", "full_attention"),
)
E = replace(M, experts=8, top=2, expert_dim=256)
PAIR = [s.Request("a", 16, 4), s.Request("b", 16, 4)]
IMAGE = dict(height=32, width=32, patch=8, merge=2, hidden=32, layers=2)


def sample(m=M, **opts):
    cfg = dict(device=B, prompt=16, output=4, exact_decode=True)
    cfg.update(opts)
    cfg["integrated"] = dict(cfg.get("integrated", {}), contract=True)
    x = s.predict(m, **cfg)
    a = x.extensions if hasattr(x, "stages") else x.metrics
    e = a["contract"]
    assert e["status"] == "checked" and not e["external_commits"]
    return dict(
        ttft_ms=getattr(x, "ttft_ms", None),
        tpot_ms=getattr(x, "tpot_ms", None),
        output_tps=getattr(x, "output_tps", a.get("output_tps")),
        peak_bytes=e["memory"]["reconstructed_bytes"],
        joules=a.get("billing", [{}])[0].get("joules", {}).get("inventory"),
        cost=a.get("billing", [{}])[0].get("cost", {}).get("inventory"),
        card_ms=a.get("runs", [{}])[0].get("card_ms"),
    )


def trials():
    # A case must move a final metric, not just an internal work counter.
    yield (
        "launch",
        "ttft_ms",
        "charge vs shadow",
        lambda high, active: sample(
            integrated=dict(
                ledger=dict(mode="charge" if active else "shadow", launch_us=2 * high)
            )
        ),
    )
    yield (
        "capture",
        "ttft_ms",
        "graph vs eager",
        lambda high, active: sample(cuda=dict(cuda_graph=active, capture_us=10 * high)),
    )
    yield (
        "private_pool",
        "peak_bytes",
        "two graphs vs one graph",
        lambda high, active: sample(
            output=4 if active else 1,
            cuda=dict(
                cuda_graph=True,
                graph_pool="private" if high else "shared",
                graph_extra_bytes=8192,
            ),
        ),
    )
    yield (
        "tile",
        "ttft_ms",
        "sole vs dominated tile",
        lambda high, active: sample(
            performance_model="hardware_aware",
            execution_profile=replace(
                s.PROFILES["b200_sxm"],
                tiles=tuple(
                    s.PROFILES["b200_sxm"].tiles[i]
                    for i in ((0,) if not high else (1,) if active else (0, 1))
                ),
            ),
        ),
    )
    yield (
        "stateful_l2",
        "tpot_ms",
        "reuse vs sub-sector capacity",
        lambda high, active: sample(
            integrated=dict(
                transactions=dict(
                    state="cold",
                    l2_bytes=(2**20 if high else 1024) if active else 1 + high,
                )
            )
        ),
    )
    yield (
        "transactions",
        "tpot_ms",
        "wide vs narrow sectors",
        lambda high, active: sample(
            block=4,
            attention_backend="paged",
            output=2,
            integrated=dict(
                access=dict(page_map=list(range(0, 18, 2)) if high else list(range(9))),
                transactions=dict(sector=1024 if active else 128),
            ),
        ),
    )
    yield (
        "staging",
        "ttft_ms",
        "three buffers vs one",
        lambda high, active: sample(
            performance_model="hardware_aware",
            prompt=256,
            integrated=dict(
                buffering=dict(
                    buffers=3 if active else 1,
                    latency_us=0.1,
                    queue_depth=1 if high else 3,
                )
            ),
        ),
    )
    yield (
        "fusion",
        "ttft_ms",
        "register budget vs blocked candidates",
        lambda high, active: sample(
            performance_model="hardware_aware",
            integrated=dict(
                kernel_us=1,
                fusion=dict(
                    joint=True,
                    registers=255 if active else 1,
                    extra_registers=254 if high else 8,
                ),
            ),
        ),
    )
    yield (
        "solve",
        "ttft_ms",
        "GDN vs GQA",
        lambda high, active: sample(
            Q if active else M,
            prompt=65,
            output=2,
            integrated=dict(operators=dict(solve_gops=5 if high else 500)),
        ),
    )
    yield (
        "sfu",
        "tpot_ms",
        "SFU bound vs hidden by HBM",
        lambda high, active: sample(
            Q,
            output=2,
            integrated=dict(
                operators=dict(
                    sfu_gops=(0.1 if high else 100)
                    if active
                    else (1e10 if high else 1e11)
                )
            ),
        ),
    )
    yield (
        "wire",
        "ttft_ms",
        "TP2 vs local",
        lambda high, active: sample(
            plan=s.Plan(tp=2 if active else 1),
            integrated=dict(network=dict(startup_us=10 * high)),
        ),
    )
    yield (
        "overlap",
        "ttft_ms",
        "three chunks vs single chunk",
        lambda high, active: sample(
            E,
            plan=s.Plan(ep=2),
            prompt=256,
            moe=dict(chunks=3 if active else 1, overlap=float(high), startup_us=2),
        ),
    )

    def routes(high, active):
        local = [[[0, 1]], [[4, 5]]]
        return sample(
            E,
            plan=s.Plan(ep=2),
            output=2,
            moe=dict(chunks=1),
            integrated=dict(
                routing=dict(
                    routes=local[::-1] if active else local, capacity_factor=8
                ),
                network=dict(startup_us=10 * high),
            ),
        )

    yield "routing", "ttft_ms", "remote vs local assignments", routes
    yield (
        "paths",
        "ttft_ms",
        "mapped vs unused switch",
        lambda high, active: sample(
            plan=s.Plan(tp=2),
            integrated=dict(
                network=dict(
                    links={"s": 0.1 if high else 1},
                    paths=[dict(kind="tp" if active else "pd", links=["s"])],
                )
            ),
        ),
    )

    def reserve(high, active):
        window = dict(
            resource=f"sm/{0 if active else 2}", start_ms=0, end_ms=2 if high else 1
        )
        return sample(
            plan=s.Plan(pp=2, batch=2),
            requests=PAIR,
            performance_model="hardware_aware",
            integrated=dict(timeline=dict(reservations=[window], microbatch_size=1)),
        )

    yield "timeline", "ttft_ms", "busy vs unrelated SM", reserve
    yield (
        "lifetime",
        "peak_bytes",
        "multiple rounds vs one round",
        lambda high, active: sample(
            output=4 if active else 1,
            integrated=dict(arena=dict(mode="reserved" if high else "simultaneous")),
        ),
    )

    def adapter(high, active):
        row = dict(id="p", prompt=16, output=4)
        if active:
            row["adapter"] = "a"
        return sample(
            requests=[row],
            integrated=dict(
                inputs=dict(
                    adapters=[dict(id="a", rank=4, cold=True)],
                    load_gbs=0.01 if high else 1,
                )
            ),
        )

    yield "adapter", "ttft_ms", "referenced vs unloaded adapter", adapter
    yield (
        "vision",
        "ttft_ms",
        "one image vs text",
        lambda high, active: sample(
            requests=[
                dict(
                    id="p",
                    prompt=16,
                    output=4,
                    **(
                        dict(vision=dict(IMAGE, layers=4 if high else 2))
                        if active
                        else {}
                    ),
                )
            ]
        ),
    )
    yield (
        "feedback",
        "tpot_ms",
        "synchronous vs pipelined CPU",
        lambda high, active: sample(
            integrated=dict(
                host=dict(feedback="sync" if active else "async", sample_us=0.01 * high)
            )
        ),
    )
    yield (
        "host",
        "ttft_ms",
        "blocking vs spare worker",
        lambda high, active: sample(
            plan=s.Plan(batch=2 if active else 1),
            integrated=dict(host=dict(workers=2 if high else 1, schedule_us=100)),
        ),
    )
    yield (
        "draft",
        "tpot_ms",
        "rejected vs fully accepted",
        lambda high, active: sample(
            requests=[s.Request("p", 16, 7)],
            pd=dict(prefill_device="b200"),
            experiment=dict(
                speculation=dict(
                    k=2, acceptance=0 if active else 1, rollback_us=10 * high
                )
            ),
        ),
    )

    def reuse(high, active):
        layers = [
            dict(
                attention="gdn",
                ffn="dense",
                geometry=dict(
                    key_heads=2, value_heads=2, key_dim=16, value_dim=16, conv_kernel=4
                ),
            ),
            dict(attention="gqa", ffn="dense"),
        ]
        cfg = s.PrefixCacheConfig(block_tokens=4, hbm_bytes=2**20, topology={})
        req = [
            s.Request(str(i), 16, 4, 100 * i, token_ids=[1] * 15, cache_namespace="a")
            for i in range(2)
        ]
        return sample(
            block=4,
            requests=req,
            prefix_cache=cfg,
            experiment=dict(architecture=dict(layers=layers)) if active else None,
            integrated=dict(snapshots=dict(interval=8 if high else 6)),
        )

    yield "snapshot", "ttft_ms", "GDN vs plain KV", reuse

    def policy(high, active):
        traffic = dict(
            qps=1000,
            duration_ms=4,
            scale_interval_ms=2,
            warmup_ms=0,
            arrivals="regular",
            min_samples=1,
            startup_ms=0.3,
            idle_ms=0,
            role_pool=dict(initial="H-", mpc=dict(windows=1, prior_qps=1000)),
        )
        ctrl = dict(chunks=[4, 16], prior_qps=1000)
        if active:
            if high:
                ctrl["shortlist"] = 1
        else:
            ctrl.update(shortlist=1, check_all=high)
        return sample(
            pd=s.PDConfig(prefill_device="b200"),
            traffic=traffic,
            integrated=dict(kernel_us=10, control=ctrl),
        )

    yield "control", "card_ms", "action shortlist vs audit-only replay", policy
    yield (
        "power",
        "joules",
        "active vs unused device rate",
        lambda high, active: sample(
            billing=dict(
                watts={"b200": 20 + 100 * (high and active), "h100": 100 + 100 * high},
                hourly=1,
            )
        ),
    )
    yield (
        "price",
        "cost",
        "active vs unused device price",
        lambda high, active: sample(
            billing=dict(
                watts=20, hourly={"b200": 1 + (high and active), "h100": 2 + high}
            )
        ),
    )
    yield (
        "report",
        "ttft_ms",
        "charged graph vs independent event study",
        lambda high, active: sample(
            **(
                dict(experiment=dict(graph=dict(prefill=[dict(id="n", ms=1 + high)])))
                if active
                else dict(theory=dict(events=dict(nodes=[dict(id="n", ms=1 + high)])))
            )
        ),
    )

    yield (
        "tensors",
        "peak_bytes",
        "large vs naturally aligned spans",
        lambda high, active: sample(
            integrated=dict(
                tensors=dict(alignment=(2**20 if active else 2) if high else 1)
            )
        ),
    )
    yield (
        "dequantize",
        "ttft_ms",
        "explicit vs native precision",
        lambda high, active: sample(
            quant=dict(weight="int4", mode="separate", zero_point=high)
            if active
            else "bf16",
            integrated=dict(access=True),
        ),
    )
    yield (
        "hbm",
        "ttft_ms",
        "active reservation vs offline study",
        lambda high, active: sample(
            **(
                dict(integrated=dict(events=dict(hbm_reserved=0.9 * high)))
                if active
                else dict(
                    theory=dict(
                        arena=dict(
                            allocations=[
                                dict(
                                    storage="mem",
                                    bytes=4096 * (1 + high),
                                    start=0,
                                    end=1,
                                )
                            ]
                        )
                    )
                )
            )
        ),
    )
    yield (
        "sampling",
        "ttft_ms",
        "top-3 vs top-4 with and without TP merge",
        lambda high, active: sample(
            plan=s.Plan(tp=2 if active else 1),
            integrated=dict(host=dict(feedback="sync", top_k=4 if high else 3)),
        ),
    )
    yield (
        "host_link",
        "tpot_ms",
        "linked packets vs zero bytes",
        lambda high, active: sample(
            integrated=dict(
                host=dict(mbps=1 if high else 1000, bytes_per_token=8 if active else 0)
            )
        ),
    )


def verify():
    for name, metric, condition, fn in trials():
        x, y, a, b = (
            fn(high, active)[metric]
            for active in (True, False)
            for high in (False, True)
        )
        assert all(isfinite(t) and t >= 0 for t in (x, y, a, b)), name
        assert not isclose(x, y, rel_tol=1e-9, abs_tol=1e-13), (name, x, y)
        assert isclose(a, b, rel_tol=1e-9, abs_tol=1e-13), (name, a, b)
        yield dict(
            mechanism=name,
            metric=metric,
            condition=condition,
            active_a=x,
            active_b=y,
            delta=y - x,
            control_a=a,
            control_b=b,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/controls.csv"))
    args = parser.parse_args()
    values = list(verify())
    assert len(values) == len({x["mechanism"] for x in values})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as out:
        table = csv.DictWriter(out, fieldnames=list(values[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(values)
    print(len(values), "positive controls and", len(values), "negative controls passed")


if __name__ == "__main__":
    main()
