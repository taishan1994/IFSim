"""Search-facing summary for fine theoretical charges."""


def summarize(result, options, pricing):
    projection = pricing.get("fine_projection", {})
    projected = projection.get("projected", {})
    ttft = projected.get("ttft_ms", getattr(result, "ttft_ms", None))
    tpot = projected.get("tpot_ms", getattr(result, "tpot_ms", None))
    tps = projected.get("output_tps", getattr(result, "output_tps", None))
    output = max(0, int(options.get("output", 128)) - 1)
    latency = (
        float(ttft) + output * float(tpot)
        if ttft is not None and tpot is not None
        else None
    )
    elapsed = getattr(result, "elapsed_ms", None)
    metrics = getattr(result, "metrics", {}) or {}
    search_metrics = metrics.get("search_metrics", {}) or {}
    cost = search_metrics.get("cost_per_good_request")
    good_qps = search_metrics.get("good_qps")
    latency_p99 = (search_metrics.get("latency_ms", {}) or {}).get("p99")
    if cost is None:
        cost = metrics.get("cost_per_good_request")
    if elapsed is None:
        elapsed = metrics.get("elapsed_ms")
    objective = options.get("objective", "throughput")
    if objective in ("latency", "ttft"):
        score = -(float(ttft) if ttft is not None else float("inf"))
    elif objective in ("tpot",):
        score = -(float(tpot) if tpot is not None else float("inf"))
    elif objective in ("cost", "energy") and cost is not None:
        score = -float(cost)
    else:
        score = float(tps) if tps is not None else float("-inf")
    return dict(
        enabled=bool(pricing.get("fine_charge", {}).get("enabled")),
        objective=objective,
        score=score,
        ttft_ms=ttft,
        tpot_ms=tpot,
        output_tps=tps,
        good_qps=good_qps,
        cost=cost,
        cost_per_good_request=cost,
        latency_p99_ms=latency_p99,
        latency_ms=latency,
        elapsed_ms=elapsed,
        slo=(projection.get("slo") or {}),
        event_replay=pricing.get("fine_event_replay", {}),
        source="unified_fine_search_summary",
    )
