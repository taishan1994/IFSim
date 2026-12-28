"""Independent speculative histories sharing one FIFO per PP stage."""

import itertools
from dataclasses import replace
from functools import lru_cache
from heapq import heappop, heappush
from math import isfinite
from random import Random

from ifsim.model.schema import Model
from ifsim.hardware.core import dimensions
from ifsim.serving.schedule import Incompatible
from ifsim.execution_engine.accounting import charge, device


def independent(
    r,
    m,
    o,
    batches,
    k,
    paths=None,
    seed=0,
    rollback_us=0,
    draft=None,
    heads=0,
    tree=None,
    request_paths=None,
):
    from ifsim.planner import predict

    p = r.plan
    from ifsim.planner.integration import current
    from ifsim.execution_engine.auxiliary import resolve
    from .mtp import projection, runs
    from math import ceil

    policy = current()
    pricing_heads = resolve(device(o), o) if policy and heads else None
    dimensions(k=k)
    per_request = request_paths is not None
    if per_request:
        if paths is not None:
            raise ValueError("choose paths or request_paths")
        paths = request_paths
        if len(paths) != p.batch:
            raise Incompatible("request_paths must match local batch")
    if sum(batches) != p.batch:
        raise Incompatible("partition the batch")
    if (
        not batches
        or len(paths) != (sum(batches) if per_request else len(batches))
        or not isfinite(rollback_us)
        or rollback_us < 0
        or type(seed) is not int
    ):
        raise ValueError(
            "one path per requested unit, integer seed and nonnegative rollback required"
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
    dr = None
    peaks = [[0, 0, 0] for _ in r.stages]
    if output > 1:
        if heads:
            extra = (
                heads * m.hidden * ceil(m.vocab / p.tp) * 2
                if policy
                else heads * m.hidden * m.vocab * 2 / p.tp
            )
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
        if policy:
            from .mtp import remember

            remember(peaks, x, not phase.startswith("draft"))
        space = max(space, max(s.activation for s in x.stages))
        return [
            e["end_ms"] - e["start_ms"]
            for e in x.extensions["pipeline"]["events"]
            if e["token"] == int(phase == "draft")
        ]

    @lru_cache(None)
    def engine(drafting):
        from ifsim.serving.pd import KERNEL_ENGINE

        return predict(d if drafting else m, p, requests=KERNEL_ENGINE, **pricing)

    @lru_cache(None)
    def packed(phase, shapes):
        nonlocal space
        from math import ceil

        from ifsim.serving.continuous import Lane
        from ifsim.execution_engine.cuda import as_cuda_config, price_round

        b = len(shapes)
        h, q = shapes[0]
        if len(set(shapes)) == 1 or (heads and phase == "draft"):
            return profile(b, phase, h, q)
        drafting = phase == "draft"
        z = d if drafting else m
        if any(h + q >= z.context for h, q in shapes):
            raise Incompatible("speculative history exceeds context")
        # All target query rows require logits, including rejected branches.
        lanes = [Lane(str(i), h, q, drafting, q, 0) for i, (h, q) in enumerate(shapes)]
        pages = sum(ceil((h + q) / (o.get("block", 1) * p.kv_ranks)) for h, q in shapes)
        parts = [(lanes, pages, 0)] * p.ep
        cost = engine(drafting)(parts, 0, o.get("cp_algorithm", "ring"))
        if not cost:
            raise Incompatible("packed verification workspace")
        row = [0.0] * p.pp
        for stage, _, op in cost["_program"]:
            row[stage] += op.ms
        cuda = o.get("cuda")
        if cuda:
            price_round(
                as_cuda_config(cuda) if isinstance(cuda, dict) else cuda,
                cost,
                parts,
                set(),
            )
            row[0] += cost["cuda"]["overhead_ms"]
        space = max(space, cost["peak_stage"]["activation"])
        if policy:
            for peak_row, stage in zip(peaks, cost["_integrated_stages"]):
                if not drafting:
                    peak_row[0] = max(peak_row[0], stage["cache"])
                peak_row[1] = max(peak_row[1], stage["activation"])
                peak_row[2] = max(peak_row[2], stage["graph_pool"])
        return row

    chains = []
    peak = 0
    offset = 0
    for micro, b in enumerate(batches):
        ids = list(range(offset, offset + b)) if per_request else [micro]
        offset += b
        chain = []
        if output > 1 and not heads:
            chain.append(("draft_init", profile(b, "draft_init"), {}))
        chain.append(("prefill", profile(b, "prefill"), dict.fromkeys(ids, 1)))
        pos = dict.fromkeys(ids, 1)
        while min(pos.values()) < output:
            draft_steps = []
            verify = []
            emit = {}
            released = 0
            for i in ids:
                n = pos[i]
                if n >= output:
                    continue
                depth = min(k, output - n - 1)
                nodes = sum(widths[:depth])
                if probs[i] is None:
                    idx = len(traces[i])
                    if depth and idx >= len(paths[i]["accepted"]):
                        raise ValueError("acceptance trace ended early")
                    a = min(depth, paths[i]["accepted"][idx]) if depth else 0
                else:
                    a = 0
                    for prob in probs[i][:depth]:
                        if rng[i].random() >= prob:
                            break
                        a += 1
                h = prompt + n - 1
                weight = 1 if per_request else b
                count = (
                    nodes
                    if not heads
                    else sum(
                        max(widths[j : min(depth, j + heads)])
                        for j in range(0, depth, heads)
                    )
                )
                if pricing_heads:
                    for j, shape in enumerate(runs(widths, depth, heads, weight)):
                        if j == len(draft_steps):
                            draft_steps.append([0] * heads)
                        for head, rows in enumerate(shape):
                            draft_steps[j][head] += rows
                    count = 0
                for j in range(count):
                    if j == len(draft_steps):
                        draft_steps.append([])
                    draft_steps[j].extend([(h + min(j, depth - 1), 1)] * weight)
                verify.extend([(h, nodes + 1)] * weight)
                emit[i] = a + 1
                released += nodes - a
                traces[i].append(
                    {
                        "micro": micro,
                        "history": h,
                        "submitted": nodes,
                        "accepted": a,
                        "released": nodes - a,
                        "committed": a + 1,
                    }
                )
                pos[i] += a + 1
                peak = max(peak, nodes)
            for shapes in draft_steps:
                if pricing_heads:
                    ms = projection(shapes, m, p, pricing_heads, policy)["ms"]
                    chain.append(("draft", [0.0] * (p.pp - 1) + [ms], {}))
                else:
                    chain.append(("draft", packed("draft", tuple(shapes)), {}))
            row = packed("verify", tuple(verify)).copy()
            row[-1] += released * rollback_us / 1000
            chain.append(("verify", row, emit))
        chains.append(chain)
    queue = [(0.0, i, 0, 0) for i in range(len(batches))]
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
            if policy and policy.ledger:
                events[-1]["emit"] = dict(emit) if isinstance(emit, dict) else {i: emit}
            if isinstance(emit, dict):
                for idx, tokens in emit.items():
                    times[idx].extend([end] * tokens)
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
        0 if policy else extra,
    )
    if policy and output > 1:
        from .mtp import residency

        out = residency(out, o, m, heads, dr, peaks)
    flow = {"ms": barrier[-1], "batches": batches, "token_ms": times, "events": events}
    if per_request:
        flow["token_weights"] = [1] * len(times)
        spec["unit"] = "request"
    return replace(
        out,
        extensions={**out.extensions, "pipeline": flow},
        decode_intervals=tuple(gaps),
    )
