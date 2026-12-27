"""Finite-output renewal model for draft, verification, commit and rollback."""

from dataclasses import replace
from functools import lru_cache

from ifsim.model.schema import Model
from ifsim.hardware.core import dimensions
from ifsim.serving.schedule import Incompatible
from ifsim.execution_engine.accounting import charge, device


def apply(
    r,
    m,
    o,
    k,
    acceptance,
    draft=None,
    tree=None,
    heads=0,
    rollback_us=0,
    accepted=None,
    *,
    _verify_batches=None,
):
    from ifsim.planner import predict

    dimensions(k=k)
    if r.extensions or o.get("prefix") or o.get("decode_batch"):
        raise ValueError("use speculation on a private synchronous baseline")
    if heads and draft is not None:
        raise ValueError("choose MTP heads or an independent draft")
    if heads:
        dimensions(heads=heads)
    widths = tree or [1] * k
    if len(widths) != k:
        raise ValueError("one width per depth")
    for w in widths:
        dimensions(width=w)
    probs = (
        list(acceptance) if isinstance(acceptance, (list, tuple)) else [acceptance] * k
    )
    if len(probs) != k or any(not 0 <= x <= 1 for x in probs) or rollback_us < 0:
        raise ValueError("invalid acceptance")
    n = o.get("output", 128) - 1
    start = o.get("prompt", 512)
    if not n:
        return charge(r, o, "speculation", {"rounds": 0, "committed": 0})
    if accepted is not None and any(
        type(x) is not int or not 0 <= x <= k for x in accepted
    ):
        raise ValueError("invalid trace")
    d = Model(**draft) if isinstance(draft, dict) else draft or m
    p = r.plan
    gpu = device(o)
    from ifsim.planner.integration import current
    from ifsim.execution_engine.auxiliary import resolve
    from .mtp import projection, runs
    from math import ceil

    policy = current()
    exact = bool(policy and o.get("exact_decode"))
    resources = resolve(gpu, o) if policy and heads else None
    pricing = {
        x: y
        for x, y in o.items()
        if x
        not in (
            "cached_tokens",
            "prompt",
            "output",
            "exact_decode",
            "logits_to_keep",
            "prefill_chunk_size",
        )
    }
    initial = 0
    extra = 0
    if not heads:
        if d.vocab != m.vocab:
            raise ValueError("draft vocabulary mismatch")
        dr = predict(d, p, prompt=start, output=n + 1, exact_decode=exact, **pricing)
        initial = dr.ttft_ms
        extra = max(s.weights + s.cache for s in dr.stages)
        draft_ms = dr.tpot_ms
    else:
        params = m.hidden * m.vocab / p.tp
        extra = (
            heads * m.hidden * ceil(m.vocab / p.tp) * 2
            if policy
            else heads * params * 2
        )
        draft_ms = max(
            2 * params * p.batch / (gpu.bf16 * 1e9), 2 * params / (gpu.bandwidth * 1e6)
        )

    verify_flows = {}
    peaks = [[0, 0, 0] for _ in r.stages]

    @lru_cache(None)
    def cost(depth, position=None):
        nodes = sum(widths[:depth])
        queries = nodes + 1
        history = min(start + n // 2, m.context - queries - 1)
        if position is not None:
            history = start + position
            if history + queries >= m.context:
                raise Incompatible("tree exceeds model context at verification")
        if history < start:
            raise Incompatible("tree exceeds model context")
        verify = predict(
            m,
            p,
            prompt=history + queries,
            cached_tokens=history,
            output=1,
            logits_to_keep=queries,
            experiment={"pipeline": {"batches": _verify_batches}}
            if _verify_batches
            else None,
            **pricing,
        )
        if policy:
            from .mtp import remember

            remember(peaks, verify)
        if _verify_batches:
            verify_flows[depth if position is None else position] = verify.extensions[
                "pipeline"
            ]
        if not verify.fits:
            raise Incompatible("verify workspace")
        draft_time = draft_ms * (
            nodes
            if not heads
            else sum(max(widths[i : i + heads]) for i in range(0, depth, heads))
        )
        if policy and heads:
            draft_time = sum(
                projection(group, m, p, resources, policy)["ms"]
                for group in runs(widths, depth, heads, p.batch)
            )
        elif exact and position is not None:
            draft_time = sum(
                dr.decode_intervals[position + j] * widths[j] for j in range(depth)
            )
        return (
            nodes,
            draft_time,
            verify.ttft_ms,
            max(s.activation for s in verify.stages),
        )

    reach = [0.0] * (n + 1)
    elapsed = [0.0] * (n + 1)
    reach[0] = 1.0
    rounds = discard = committed = 0.0
    releases = [0.0] * n
    peak = workspace = 0
    trace = []
    checked = {}
    for i in range(n):
        if not reach[i]:
            continue
        depth = min(k, n - i - 1)
        nodes, dt, vt, space = cost(depth, i if exact else None)
        checked[i if exact else depth] = dict(
            depth=depth,
            nodes=nodes,
            draft_ms=dt,
            verify_ms=vt,
            **({"history": start + i} if exact else {}),
        )
        peak = max(peak, nodes)
        workspace = max(workspace, space)
        rounds += reach[i]
        if accepted is not None:
            if len(trace) >= len(accepted) and depth:
                raise ValueError("acceptance trace ended early")
            outcomes = [(min(depth, accepted[len(trace)] if depth else 0), 1.0)]
        else:
            outcomes = []
            survive = 1.0
            for j, a in enumerate(probs[:depth]):
                outcomes.append((j, survive * (1 - a)))
                survive *= a
            outcomes.append((depth, survive))
        for j, prob in outcomes:
            if not prob:
                continue
            end = i + j + 1
            weight = prob * reach[i]
            released = nodes - j
            time = dt + vt + released * rollback_us / 1000
            value = prob * elapsed[i] + weight * time
            elapsed[end] += value
            reach[end] += weight
            committed += weight * (j + 1)
            discard += weight * released
            for z in range(i, end):
                releases[z] += value
            if accepted is not None:
                trace.append(
                    {
                        "start": i,
                        "submitted": nodes,
                        "accepted": j,
                        "committed": j + 1,
                        "released": released,
                    }
                )
    if abs(reach[n] - 1) > 1e-7 or abs(committed - n) > 1e-6:
        raise ArithmeticError("speculative probability mass lost")
    kv_per_row = max(s.cache for s in r.stages) / (start + n)
    extra += peak * kv_per_row + max(0, workspace - max(s.activation for s in r.stages))
    report = {
        "verify_flows": verify_flows,
        "rounds": rounds,
        "committed": committed,
        "discarded": discard,
        "trace": trace,
        "temporary_rows": peak,
        "remaining_temporary_rows": 0,
        "expected_release_ms": releases,
        "verify": [checked[i] for i in sorted(checked)],
    }
    out = charge(
        r,
        o,
        "speculation",
        report,
        initial,
        elapsed[n] / n - r.tpot_ms,
        0 if policy else extra,
    )
    if policy:
        from .mtp import residency

        out = residency(out, o, m, heads, dr if not heads else None, peaks)
    return replace(
        out, decode_intervals=tuple(b - a for a, b in zip([0.0, *releases], releases))
    )


def combined(r, m, o, pipeline, speculation):
    """Synchronous full-batch draft, pipelined target, barrier before rollback."""
    if "paths" in speculation or "request_paths" in speculation:
        from ifsim.model.independent import independent

        if "acceptance" in speculation or "accepted" in speculation:
            raise ValueError("independent paths replace shared acceptance")
        return independent(r, m, o, pipeline["batches"], **speculation)
    from ifsim.execution_engine.pipeline import apply as flow

    first = flow(r, m, dict(o, output=1), **pipeline).extensions["pipeline"]
    batches = pipeline["batches"]
    result = apply(r, m, o, **speculation, _verify_batches=batches)
    spec = result.extensions["speculation"]
    initial = result.ttft_ms - r.ttft_ms
    times = [[initial + row[0]] for row in first["token_ms"]]
    for row in times:
        row.extend(
            initial + first["ms"] + x for x in spec.get("expected_release_ms", [])
        )
    report = dict(
        first,
        token_ms=times,
        ms=times[-1][-1],
        prefill_ms=first["ms"],
        draft_prefill_ms=initial,
        events=[
            dict(x, start_ms=x["start_ms"] + initial, end_ms=x["end_ms"] + initial)
            for x in first["events"]
        ],
    )
    return charge(result, o, "pipeline", report, first["ms"] - r.ttft_ms)
