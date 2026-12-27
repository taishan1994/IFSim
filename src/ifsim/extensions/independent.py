"""Independent speculative histories sharing one FIFO per PP stage."""

import itertools
from dataclasses import replace
from functools import lru_cache
from heapq import heappop, heappush
from math import isfinite
from random import Random

from ..config import Model
from ..core import dimensions
from ..schedule import Incompatible
from .engine import charge, device


def independent(
    r, m, o, batches, k, paths, seed=0, rollback_us=0, draft=None, heads=0, tree=None
):
    from ..planner import predict

    p = r.plan
    dimensions(k=k)
    if sum(batches) != p.batch:
        raise Incompatible("partition the batch")
    if (
        not batches
        or len(paths) != len(batches)
        or not isfinite(rollback_us)
        or rollback_us < 0
        or type(seed) is not int
    ):
        raise ValueError(
            "one path per microbatch, integer seed and nonnegative rollback required"
        )
    if o.get("prefix") or o.get("decode_batch") or (heads and draft is not None):
        raise ValueError("private prompts and one draft mechanism required")
    widths = tree if tree is not None else [1] * k
    if len(widths) != k:
        raise ValueError("one width per depth")
    for w in widths:
        dimensions(width=w)
    if heads:
        dimensions(heads=heads)
    d = Model(**draft) if isinstance(draft, dict) else draft or m
    if d.vocab != m.vocab:
        raise ValueError("draft vocabulary mismatch")
    prompt = o.get("prompt", 512)
    output = o.get("output", 128)
    for b in batches:
        dimensions(batch=b)
    rng = [Random(f"{seed}/{i}") for i in range(len(paths))]
    probs = []
    for path in paths:
        if set(path) == {"accepted"}:
            if any(type(x) is not int or not 0 <= x <= k for x in path["accepted"]):
                raise ValueError("invalid accepted trace")
            probs.append(None)
        elif set(path) == {"acceptance"}:
            a = path["acceptance"]
            a = a if isinstance(a, (list, tuple)) else [a] * k
            if len(a) != k or any(not 0 <= x <= 1 for x in a):
                raise ValueError("invalid conditional acceptance")
            probs.append(a)
        else:
            raise ValueError("use accepted or acceptance per path")
    pricing = {
        x: y
        for x, y in o.items()
        if x
        not in (
            "prompt",
            "output",
            "cached_tokens",
            "exact_decode",
            "logits_to_keep",
            "prefill_chunk_size",
        )
    }
    traces = [[] for _ in paths]
    times = [[] for _ in paths]
    space = max(s.activation for s in r.stages)
    extra = 0
    if output > 1:
        if heads:
            extra = heads * m.hidden * m.vocab * 2 / p.tp
        else:
            dr = predict(d, p, prompt=prompt, output=output, **pricing)
            extra = max(s.weights + s.cache for s in dr.stages)
            space = max(space, max(s.activation for s in dr.stages))

    @lru_cache(None)
    def profile(b, phase, h=0, q=1):
        nonlocal space
        if phase == "draft" and heads:
            gpu = device(o)
            params = m.hidden * m.vocab / p.tp
            return [0.0] * (p.pp - 1) + [
                max(
                    2 * b * params / (gpu.bf16 * 1e9),
                    2 * params / (gpu.bandwidth * 1e6),
                )
            ]
        cfg = dict(pricing, prompt=prompt, output=1)
        if phase == "prefill":
            cfg.update(
                cached_tokens=o.get("cached_tokens", 0),
                prefill_chunk_size=o.get("prefill_chunk_size"),
                logits_to_keep=o.get("logits_to_keep", 1),
            )
        elif phase == "verify":
            if h + q >= m.context:
                raise Incompatible("verification tree exceeds context")
            cfg.update(prompt=h + q, cached_tokens=h, logits_to_keep=q)
        elif phase == "draft":
            cfg.update(prompt=h, output=2)
        x = predict(
            d if phase.startswith("draft") else m,
            replace(p, batch=b),
            experiment={"pipeline": {"batches": [b]}},
            **cfg,
        )
        if not x.fits:
            raise Incompatible("microbatch exceeds stage capacity")
        space = max(space, max(s.activation for s in x.stages))
        return [
            e["end_ms"] - e["start_ms"]
            for e in x.extensions["pipeline"]["events"]
            if e["token"] == int(phase == "draft")
        ]

    # Each chain is predetermined by its own acceptance draws; timing still
    # depends on every other chain through the shared stage queues.
    chains = []
    peak = 0
    for i, b in enumerate(batches):
        chain = []
        if output > 1 and not heads:
            chain.append(("draft_init", profile(b, "draft_init"), 0))
        chain.append(("prefill", profile(b, "prefill"), 1))
        n = 1
        while n < output:
            depth = min(k, output - n - 1)
            nodes = sum(widths[:depth])
            if probs[i] is None:
                idx = len(traces[i])
                if depth and idx >= len(paths[i]["accepted"]):
                    raise ValueError("microbatch acceptance trace ended early")
                a = min(depth, paths[i]["accepted"][idx]) if depth else 0
            else:
                a = 0
                for prob in probs[i][:depth]:
                    if rng[i].random() >= prob:
                        break
                    a += 1
            h = prompt + n - 1
            count = (
                nodes
                if not heads
                else sum(
                    max(widths[j : min(depth, j + heads)])
                    for j in range(0, depth, heads)
                )
            )
            for j in range(count):
                chain.append(("draft", profile(b, "draft", h + min(j, depth - 1)), 0))
            row = profile(b, "verify", h, nodes + 1).copy()
            row[-1] += (nodes - a) * rollback_us / 1000
            chain.append(("verify", row, a + 1))
            traces[i].append(
                {
                    "history": h,
                    "submitted": nodes,
                    "accepted": a,
                    "released": nodes - a,
                    "committed": a + 1,
                }
            )
            n += a + 1
            peak = max(peak, nodes)
        chains.append(chain)
    queue = [(0.0, i, 0, 0) for i in range(len(paths))]
    free = [0.0] * p.pp
    events = []
    while queue:
        ready, i, index, s = heappop(queue)
        phase, row, emit = chains[i][index]
        start = max(free[s], ready)
        end = start + row[s]
        free[s] = end
        events.append(
            {
                "micro": i,
                "phase": phase,
                "stage": s,
                "start_ms": start,
                "end_ms": end,
                "wait_ms": start - ready,
            }
        )
        if s + 1 < p.pp:
            heappush(queue, (end, i, index, s + 1))
        else:
            times[i].extend([end] * emit)
            if index + 1 < len(chains[i]):
                first_stage = (
                    p.pp - 1 if heads and chains[i][index + 1][0] == "draft" else 0
                )
                heappush(queue, (end, i, index + 1, first_stage))
    barrier = [max(t) for t in zip(*times)]
    gaps = [b - a for a, b in itertools.pairwise(barrier)]
    extra += (
        peak * max(s.cache for s in r.stages) / (prompt + output - 1)
        + space
        - max(s.activation for s in r.stages)
    )
    spec = {
        "paths": traces,
        "seed": seed,
        "remaining_temporary_rows": 0,
        "rounds": [len(t) for t in traces],
        "committed": [len(t) - 1 for t in times],
    }
    out = charge(
        r,
        o,
        "speculation",
        spec,
        barrier[0] - r.ttft_ms,
        sum(gaps) / max(1, len(gaps)) - (r.tpot_ms or 0),
        extra,
    )
    flow = {"ms": barrier[-1], "batches": batches, "token_ms": times, "events": events}
    return replace(
        out,
        extensions={**out.extensions, "pipeline": flow},
        decode_intervals=tuple(gaps),
    )
