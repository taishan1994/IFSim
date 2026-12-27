"""Finite-grid scoring for split deployments, dependent turns and open PD."""

from dataclasses import replace
from contextvars import ContextVar

capture = ContextVar("ifsim_certify_runs", default=False)
from ifsim.serving.pd import PDConfig
from ifsim.serving.continuous import distribution


def configure(opts, plan, multiple, limits):
    pd = opts.get("pd")
    if isinstance(pd, dict):
        pd = PDConfig(**pd)
    if not pd and multiple:
        raise ValueError("a unified prefix pool requires explicit arrivals")
    if multiple:
        size = pd.concurrency or plan.requests
        pd = replace(pd, concurrency=size, request_count=multiple * size)
    opts["pd"] = pd
    for name in ("ttft_ms", "tpot_ms"):
        cap = limits.get("max_" + name)
        if cap is not None:
            key = "target_" + name
            opts[key] = min(opts.get(key) or cap, cap)
    if not pd:
        return plan.cards
    traffic = opts.get("traffic")
    if traffic and traffic.role_pool:
        return len(traffic.role_pool.initial) * plan.cards
    return (
        pd.prefill_plan.cards * pd.prefill_instances + plan.cards * pd.decode_instances
    )


def task_run(result):
    m = result.metrics
    return dict(
        nodes=[
            dict(
                ttft_ms=r["ttft_ms"],
                tpot_ms=r["tpot_ms"],
                max_gap_ms=r["max_gap_ms"],
                latency_ms=r["latency_ms"],
            )
            for r in result.requests
        ],
        peak_bytes=result.peak_bytes,
        input_tps=result.input_tps,
        output_tps=result.output_tps,
        tool_cost=m.get("tool_cost", 0),
        met=result.joint_slo["met"],
    )


def scores(x, cards, price, limits):
    from .certificate import sample

    if getattr(x, "traffic", None):
        cfg = x.traffic
        for run in x.metrics["runs"]:
            seed = run["seed"]
            tasks = [
                r
                for r in x.tasks
                if r["seed"] == seed
                and r["status"] == "completed"
                and cfg.warmup_ms <= r["arrival_ms"] < cfg.horizon
            ]
            members = {k for r in tasks for k in r["nodes"]}
            req = [r for r in x.requests if r["seed"] == seed and r["id"] in members]
            failures = list(run["violations"])
            if not req:
                yield dict(seed=seed, failures=failures or ["no completions"])
                continue
            if run["hit_rate"] < limits.get("min_hit_rate", 0):
                failures.append("min_hit_rate")
            row = sample(
                req,
                run["end_ms"],
                cards,
                price,
                run["good"],
                run["good_qps"],
                run["input_tps"],
                run["output_tps"],
                run["peak_bytes"],
                limits,
                failures,
                check_max=False,
                latencies=[r["latency_ms"] for r in tasks],
                extra_cost=run["tool_cost"],
            )
            row.update(
                seed=seed,
                success=run["success_rate"],
                hit_rate=run["hit_rate"],
                max_gap_ms=max((r["max_gap_ms"] or 0 for r in req), default=0),
            )
            yield row
        return
    if "monte_carlo" in x.metrics:
        runs = x.metrics["monte_carlo"]["runs"]
    else:
        tasks = x.metrics.get("tasks", x.requests)
        runs = [
            dict(
                **task_run(x),
                latencies_ms=[r["latency_ms"] for r in tasks],
                elapsed_ms=x.elapsed_ms,
                good_tasks=x.metrics.get("good_tasks", len(tasks)),
            )
        ]
    for run in runs:
        elapsed = run["elapsed_ms"]
        good = run["good_tasks"]
        failures = []
        if not run["met"]:
            failures.append("pool_slo")
        if good != len(run["latencies_ms"]):
            failures.append("task_slo")
        row = sample(
            run["nodes"],
            elapsed,
            cards,
            price,
            good,
            good * 1000 / elapsed,
            run["input_tps"],
            run["output_tps"],
            run["peak_bytes"],
            limits,
            failures,
            latencies=run["latencies_ms"],
            extra_cost=run["tool_cost"],
        )
        gaps = distribution(r["max_gap_ms"] for r in run["nodes"])
        row["max_gap_ms"] = gaps["max"] if gaps else 0
        if "seed" in run:
            row["seed"] = run["seed"]
        yield row
