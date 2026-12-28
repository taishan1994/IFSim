"""Regenerate independent path controls and audit committed Planner clocks.

python examples/path_matrix.py --output build/paths.csv
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import ifsim as s

M = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
B = s.DEVICES["b200"]

req = [s.Request("one", 16, 4), s.Request("two", 16, 4)]
agent_trace = [
    s.Request("p", 16, 2, token_ids=[1] * 16, generated_ids=[2, 2]),
    s.Request("a", 2, 2, parent_id="p", token_ids=[3] * 2, generated_ids=[4, 5]),
    s.Request("b", 2, 2, parent_id="p", token_ids=[6, 7], generated_ids=[8, 9]),
    s.Request("j", 1, 2, parent_ids=("a", "b"), token_ids=[10]),
]
agent = s.AgentConfig(steps={"a": s.Step(tools={"x": s.Tool([[2, 1]], cost=0.01)})})
pool = s.PrefixCacheConfig(block_tokens=8, hbm_bytes=16384, topology={})
traffic = dict(
    qps=1000,
    duration_ms=5,
    arrivals="regular",
    warmup_ms=0,
    min_samples=1,
    seeds=[1],
    trace=True,
)
pd = dict(prefill_device="b200", trace=True)
cases = dict(
    static={},
    continuous=dict(requests=req),
    stream=dict(
        requests=req, experiment=dict(pipeline=dict(microbatch_size=1, streaming=True))
    ),
    open=dict(traffic=traffic),
    pd=dict(pd=pd, requests=req),
    open_pd=dict(pd=pd, traffic=traffic),
    prefix=dict(prefix_cache=pool, requests=agent_trace),
    agent=dict(requests=agent_trace, agent=agent, prefix_cache=pool),
)
# Each feature is tested independently on the otherwise unchanged route.
setups = dict(
    defaults={},
    priced=dict(integrated=True),
    kernel=dict(integrated=dict(kernel_us=2)),
    host=dict(integrated=dict(host=dict(schedule_us=100))),
    arena=dict(
        integrated=dict(
            arena=dict(
                allocations=[dict(storage="temporary", start=0, end=1, bytes=8192)]
            )
        )
    ),
    hardware=dict(performance_model="hardware_aware"),
    quant=dict(quant="fp8"),
    cta=dict(cuda=dict(cta_schedule=True)),
    paged=dict(attention_backend="paged", block=8),
    cuda=dict(
        cuda=dict(
            cuda_graph=True,
            launch_us=1,
            replay_us=0.5,
            capture_us=3,
            graph_pool="private",
            graph_extra_bytes=4096,
        )
    ),
    auto_prefix=dict(integrated=dict(prefix=dict(tokens=8, pages=8)), block=8),
    vision=dict(
        experiment=dict(
            multimodal=dict(
                vision=dict(height=32, width=32, patch=8, merge=2, hidden=32, layers=2)
            )
        )
    ),
    lora=dict(experiment=dict(multimodal=dict(adapters=[dict(id="l", rank=4)]))),
    sampling=dict(
        experiment=dict(output_path=dict(top_k=8, top_p=0.9, detokenize_tps=10000))
    ),
    speculation=dict(experiment=dict(speculation=dict(k=2, acceptance=1))),
    layers=dict(
        experiment=dict(
            architecture=dict(
                layers=[
                    dict(attention="gqa", ffn="dense", geometry=dict(intermediate=512))
                ]
                * 2
            )
        )
    ),
    graph=dict(experiment=dict(graph=dict(prefill=[dict(id="n", ms=2)]))),
    formats=dict(
        experiment=dict(
            formats=dict(
                tensors=[
                    dict(
                        name="x",
                        shape=[256, 512],
                        source="bf16",
                        wire="int8",
                        target="bf16",
                        resident=True,
                    )
                ]
            )
        )
    ),
    lifetime=dict(
        experiment=dict(
            lifetime=dict(allocations=[dict(storage="tmp", start=0, end=1, bytes=8192)])
        )
    ),
    locality=dict(
        experiment=dict(
            locality=dict(
                kernels=[dict(reads={"table": 65536}, writes={"out": 65536})],
                l2_bytes=8192,
            )
        )
    ),
    pipeline=dict(experiment=dict(pipeline=dict(batches=[1, 1]))),
    network=dict(
        experiment=dict(
            network=dict(
                flows=[dict(id="f", bytes=1024, paths=[["direct"]])],
                links=dict(direct=10),
            )
        )
    ),
    no_fusion=dict(integrated=dict(fusion=False)),
    no_events=dict(integrated=dict(events=False)),
    no_transactions=dict(integrated=dict(transactions=False)),
    no_buffering=dict(integrated=dict(buffering=False)),
    no_network=dict(integrated=dict(network=False)),
    sidecar=dict(theory=dict(events=dict(nodes=[dict(id="z", ms=100)]))),
)


setups.update(
    tensors=dict(integrated=dict(tensors=dict(alignment=8192))),
    ledger=dict(integrated=dict(ledger=dict(mode="charge", launch_us=2))),
    shadow=dict(integrated=dict(ledger=dict(mode="shadow", launch_us=2))),
    cache_state=dict(integrated=dict(transactions=dict(l2_bytes=2**20, state="cold"))),
    staged=dict(
        integrated=dict(buffering=dict(staged=True, latency_us=0.1, queue_depth=2))
    ),
    joint=dict(
        performance_model="hardware_aware", integrated=dict(fusion=dict(joint=True))
    ),
    operators=dict(integrated=dict(operators=dict(sfu_gops=1))),
    access=dict(integrated=dict(access=True)),
    timeline=dict(integrated=dict(timeline=True)),
    reserved=dict(integrated=dict(arena=dict(mode="reserved"))),
    simultaneous=dict(integrated=dict(arena=dict(mode="simultaneous"))),
    paths=dict(
        integrated=dict(
            network=dict(
                links={"up": 0.01, "down": 0.02},
                paths=[dict(kind="*", links=["up", "down"])],
            )
        )
    ),
    feedback=dict(integrated=dict(host=dict(feedback="sync", sample_us=100, top_k=8))),
    snapshots=dict(integrated=dict(snapshots=dict(interval=8))),
    control=dict(integrated=dict(control=dict(chunks=[4, 16], prior_qps=1000))),
    billing=dict(billing=dict(watts=100, hourly=2)),
    exact=dict(exact_decode=True),
    combo=dict(
        performance_model="hardware_aware",
        cuda=setups["cuda"]["cuda"],
        exact_decode=True,
        integrated=dict(
            tensors=True,
            operators=dict(sfu_gops=20),
            access=True,
            transactions=dict(l2_bytes=1234567, state="cold"),
            buffering=dict(staged=True),
            fusion=dict(joint=True),
        ),
    ),
    charged_timeline=dict(
        integrated=dict(
            ledger=dict(mode="charge", launch_us=1, allocate_us=1),
            timeline=True,
            tensors=True,
        )
    ),
    host_stream=dict(integrated=dict(host=dict(stream_tokens=2, detokenize_us=50))),
)
FIELDS = ("ttft_ms", "tpot_ms", "output_tps", "peak_gib", "elapsed_ms")


def overrides(flag):
    """Configuration merged into each route, before its independent audit rerun."""
    return {"integrated": flag != "defaults", **setups[flag]}


def run(route, flag, observe=False):
    params = overrides(flag)
    ctx = cases[route]
    plan = (
        s.Plan(batch=2, pp=2 if route == "stream" else 1)
        if route not in ("prefix", "agent")
        else s.Plan()
    )
    opts = dict(ctx, block=8)
    if "experiment" in params:
        opts["experiment"] = {**ctx.get("experiment", {}), **params["experiment"]}
    opts.update({k: v for k, v in params.items() if k != "experiment"})
    if observe and opts["integrated"]:
        base = opts["integrated"]
        opts["integrated"] = dict(
            {} if base is True else base, contract=dict(strict=False)
        )
    return s.predict(M, plan, device=B, prompt=16, output=4, **opts)


def score(x):
    if hasattr(x, "stages"):
        return dict(
            ttft_ms=x.ttft_ms,
            tpot_ms=x.tpot_ms,
            output_tps=x.output_tps,
            peak_gib=x.peak.total / 2**30,
            elapsed_ms=None,
        )
    m = x.metrics

    def worst(key):
        return max((v[key] for v in x.requests if v.get(key) is not None), default=0.0)

    size = (
        getattr(x, "peak_bytes", None)
        or m.get("peak_bytes")
        or max((r.get("peak_bytes", 0) for r in m.get("runs", [])), default=0)
    )
    return dict(
        ttft_ms=worst("ttft_ms"),
        tpot_ms=worst("tpot_ms"),
        output_tps=getattr(x, "output_tps", m.get("output_tps")),
        peak_gib=size / 2**30,
        elapsed_ms=getattr(x, "elapsed_ms", None),
    )


def changed(a, b):
    return "|".join(
        k
        for k in FIELDS
        if a[k] != b[k]
        and (
            a[k] is None
            or b[k] is None
            or not math.isclose(a[k], b[k], rel_tol=1e-10, abs_tol=1e-12)
        )
    )


def case(route, flag, baseline):
    row = dict(
        route=route,
        setting=flag,
        status="",
        changed="",
        **dict.fromkeys(FIELDS),
        request_count=None,
        memory_entries=None,
        applied="",
        tokens=None,
        external=None,
        reason="",
    )
    try:
        x = run(route, flag)
    except ValueError as err:
        return dict(row, status="unsupported", reason=str(err))
    stats = score(x)
    row.update(
        stats, changed=changed(stats, baseline), applied="|".join(x.pricing["applied"])
    )
    if flag == "defaults":
        return dict(row, status="legacy")
    try:
        y = run(route, flag, True)
    except ValueError as err:
        return dict(row, status="incomplete", reason=str(err))
    diff = changed(stats, score(y))
    e = (y.extensions if hasattr(y, "stages") else y.metrics)["contract"]
    row.update(
        tokens=e["tokens"],
        external=e["external_commits"],
        request_count=e["requests"],
        memory_entries=e["memory"]["entries"],
    )
    if diff:
        return dict(row, status="failed", reason="trace altered " + diff)
    return dict(row, status=e["status"], reason="|".join(e["failed"] + e["missing"]))


def baseline(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {(r["route"], r["setting"]): r for r in rows}
    assert len(records) == len(rows) == 224
    assert set(records) == {
        (route, flag) for route in cases for flag in list(setups)[:28]
    }
    return records


def expected_rejection(route, flag):
    if route == "static":
        return False
    return (
        flag in ("sampling", "formats", "lifetime", "locality", "pipeline", "network")
        or flag == "graph"
        and route in ("open", "stream")
        or flag == "vision"
        and route in ("open", "open_pd", "prefix", "agent")
        or flag == "lora"
        and route in ("open", "open_pd")
    )


def compare(row, prior):
    route, flag = row["route"], row["setting"]
    if row["status"] in ("checked", "unsupported", "legacy"):
        # Regressions must not silently turn into "unsupported".
        assert (row["status"] == "unsupported") == expected_rejection(route, flag), row
    if row["status"] == "unsupported":
        reason = "experiment requires static Planner inputs"
        if route == "open" and flag != "pipeline":
            reason = "streaming supports architecture, speculation and pipeline"
        if flag == "vision" and route == "prefix":
            reason = "parent and child must share a cache namespace"
        if flag == "vision" and route == "agent":
            reason = "missing or incompatible parent"
        assert row["reason"] == reason, row
    prev = prior.get((route, flag))
    if prev is None:
        return "new_test"
    if row["status"] == "unsupported":
        assert prev["error"]
        return "still_unsupported"
    if prev["error"]:
        return "newly_supported"
    return (
        changed(row, {k: float(prev[k]) if prev[k] else None for k in FIELDS})
        or "unchanged"
    )


def matrix():
    for route in cases:
        ref = score(run(route, "priced"))
        for flag in setups:
            yield case(route, flag, ref)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("build/paths.csv"))
    p.add_argument("--baseline", type=Path, default=Path("docs/data/paths-v2828.csv"))
    args = p.parse_args()
    prior = baseline(args.baseline)
    comparison = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = Counter()
    with args.output.open("w", newline="", encoding="utf-8") as out:
        for row in matrix():
            row["vs_v2828"] = compare(row, prior)
            comparison[row["vs_v2828"]] += 1
            if not records:
                table = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                table.writeheader()
            table.writerow(row)
            records[row["status"]] += 1
            if row["status"] in ("failed", "incomplete"):
                print(
                    row["route"],
                    row["setting"],
                    row["status"],
                    row["reason"],
                    flush=True,
                )
    config_path = args.output.with_name(args.output.stem + "-settings.json")
    config_path.write_text(
        json.dumps({k: overrides(k) for k in setups}, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(dict(records), dict(comparison))
    assert sum(records.values()) == len(cases) * len(setups)
    assert records["legacy"] == len(cases)
    assert not records["failed"] and not records["incomplete"]


if __name__ == "__main__":
    main()
