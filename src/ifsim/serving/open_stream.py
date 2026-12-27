"""Finite open arrival replays with cooperative cancellation."""

from dataclasses import dataclass
from math import inf
from .continuous import Request, distribution
from .traffic import TrafficConfig
from ifsim.hardware.core import positive
from ifsim.validation import audit


@dataclass(frozen=True)
class TimedRequest(Request):
    deadline: float = inf


def stream(
    result,
    model,
    options,
    reports,
    *,
    traffic=None,
    speculation=None,
    timeout_ms=None,
    microbatch_size=None,
    cached_tokens=0,
    replay_options=None,
):
    from ifsim.planner import predict

    cfg = traffic or options.get("traffic")
    if isinstance(cfg, dict):
        cfg = TrafficConfig(**cfg)
    if not isinstance(cfg, TrafficConfig):
        raise ValueError("provide traffic")
    if timeout_ms is not None:
        positive(timeout=timeout_ms)
    opts = {
        k: v
        for k, v in options.items()
        if k
        in (
            "device",
            "dtype",
            "kv_dtype",
            "quant",
            "quant_overrides",
            "topology",
            "block",
            "prefill_chunk_size",
            "max_num_batched_tokens",
            "max_cache_pages",
            "performance_model",
            "serving",
            "cuda",
            "preemption",
            "reserve",
            "attention_backend",
            "scheduling_policy",
        )
    }
    opts.update(replay_options or {})
    opts.setdefault("scheduling_policy", "priority")
    exp = dict(
        pipeline=dict(
            streaming=True, microbatch_size=microbatch_size or result.plan.batch
        )
    )
    if "architecture" in (options.get("experiment") or {}):
        exp["architecture"] = options["experiment"]["architecture"]
    runs = []
    for seed in cfg.seeds:
        rows = []
        for t, r in cfg.generate(
            seed, options.get("prompt", 512), options.get("output", 128)
        ):
            deadline = r.arrival_ms + timeout_ms if timeout_ms is not None else inf
            rows.append(
                TimedRequest(
                    r.id,
                    r.prompt,
                    r.output,
                    r.arrival_ms,
                    t.priority,
                    deadline=deadline,
                )
            )
        if not rows:
            runs.append(
                dict(
                    seed=seed,
                    arrivals=0,
                    completed=0,
                    cancelled=0,
                    requests=[],
                    good_qps=0,
                )
            )
            continue
        if speculation:
            exp["speculation"] = dict(speculation, seed=seed)
        x = predict(
            model,
            result.plan,
            requests=rows,
            experiment=exp,
            cached_tokens=cached_tokens,
            **opts,
        )
        cancelled = 0
        valid = []
        for req in x.requests:
            expired = req["completion_ms"] > req["deadline"]
            req.pop("deadline")
            req["cancelled"] = expired
            cancelled += expired
            if not expired and cfg.warmup_ms <= req["completion_ms"] < cfg.horizon:
                valid.append(req)
        runs.append(
            dict(
                seed=seed,
                arrivals=len(rows),
                completed=len(rows) - cancelled,
                cancelled=cancelled,
                good_qps=len(valid) * 1000 / cfg.duration_ms,
                latency=distribution(a["latency_ms"] for a in valid),
                preemptions=x.preemptions,
                requests=x.requests,
                peak_bytes=x.peak_bytes,
                speculation=x.metrics.get("speculation"),
                audit=audit(x),
                elapsed_ms=x.elapsed_ms,
            )
        )
    return dict(runs=runs, good_qps=sum(r["good_qps"] for r in runs) / len(runs))
