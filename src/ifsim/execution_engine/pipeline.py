"""Forward-only stage queues with autoregressive feedback."""

import itertools
from dataclasses import replace
from heapq import heappop, heappush

from ifsim.hardware.core import dimensions, positive
from ifsim.execution_engine.cuda import CudaConfig, as_cuda_config
from ifsim.execution_engine.accounting import charge


def balance(costs, pp):
    """Minimum maximum contiguous load for pp nonempty stages."""
    sums = [0.0]
    for value in costs:
        sums.append(sums[-1] + value)
    row = {0: (0.0, [])}
    for stage in range(pp):
        nxt = {}
        for end in range(stage + 1, len(sums)):
            nxt[end] = min(
                (max(load, sums[end] - sums[k]), bounds + [end])
                for k, (load, bounds) in row.items()
                if k < end
            )
        row = nxt
    return row[len(costs)]


def simulate(profiles, steps):
    free = [0.0] * len(profiles[0][0])
    tokens = [[] for _ in profiles]
    events = []
    q = [(0.0, i, 0, 0) for i in range(len(profiles))]
    busy = 0.0
    while q:
        ready, i, j, k = heappop(q)
        start = max(ready, free[k])
        ms = profiles[i][j][k]
        end = start + ms
        free[k] = end
        busy += ms
        events.append(
            {
                "micro": i,
                "token": j,
                "stage": k,
                "start_ms": start,
                "end_ms": end,
                "wait_ms": start - ready,
            }
        )
        if k + 1 < len(free):
            heappush(q, (end, i, j, k + 1))
        else:
            tokens[i].append(end)
            if j + 1 < steps:
                heappush(q, (end, i, j + 1, 0))
    return {
        "ms": max(free),
        "token_ms": tokens,
        "events": events,
        "bubble": 1 - busy / (len(free) * max(free)),
    }


def apply(r, m, o, batches, prefill=None, decode=None):
    from ifsim.planner import predict

    p = r.plan
    if prefill is None and decode is not None:
        raise ValueError("provide both explicit stage arrays")
    steps = o.get("output", 128)
    if sum(batches) != p.batch or not batches or o.get("decode_batch"):
        from ifsim.serving.schedule import Incompatible

        raise Incompatible("partition the foreground batch only")
    for b in batches:
        dimensions(batch=b)
    if len(r.extensions):
        raise ValueError("pipeline needs unmodified stage prices")
    profiles = {}
    recommendation = None
    for b in set(batches):
        if prefill is not None:
            for row in [prefill, decode or prefill]:
                if len(row) != p.pp:
                    raise ValueError("one duration per stage required")
                for x in row:
                    positive(stage=x)
            profiles[b] = [prefill] + [decode or prefill] * (steps - 1)
            continue
        cuda = o.get("cuda") or {}
        trace = (
            replace(cuda, kernel_trace=True)
            if isinstance(cuda, CudaConfig)
            else as_cuda_config(dict(cuda, kernel_trace=True))
        )
        x = predict(m, replace(p, batch=b), **dict(o, cuda=trace))
        first = [0.0] * p.pp
        layers = [0.0] * m.layers
        dec = []
        for sub in x.execution["submissions"]:
            is_dec = sub["batch"][0] == "decode"
            row = [0.0] * p.pp if is_dec else first
            row[0] += sub["overhead_ms"]
            for op in sub["program"]:
                row[op["stage"]] += op["isolated_ms"]
                if (
                    not is_dec
                    and 0 <= op["layer"] < m.layers
                    and op["op"] != "pipeline"
                ):
                    layers[op["layer"]] += op["isolated_ms"]
            if is_dec:
                dec.append(row)
        first[0] += x.ttft_ms - sum(first)
        if min(first) < -1e-8:
            raise ValueError("unsupported overlapping stage accounting")
        if b == max(batches):
            load, bounds = balance(layers, p.pp)
            recommendation = {"layer_ends": bounds, "peak_prefill_layer_ms": load}
        if len(dec) != steps - 1 and steps > 1:
            from statistics import mean

            dec = [[mean(x) for x in zip(*dec)]] * (steps - 1)
        profiles[b] = [first] + dec
    report = simulate([profiles[b] for b in batches], steps)
    report.update(batches=batches, proposed_split=recommendation)
    times = [max(t) for t in zip(*report["token_ms"])]
    gaps = [b - a for a, b in itertools.pairwise(times)]
    out = charge(
        r,
        o,
        "pipeline",
        report,
        times[0] - r.ttft_ms,
        sum(gaps) / max(1, len(gaps)) - (r.tpot_ms or 0),
    )
    return replace(out, decode_intervals=tuple(gaps))


def round_pipeline(full, parts, size, cuda, price):
    """A microbatch comprises up to size lanes per EP source."""
    from collections import Counter

    profiles, groups, program, experts = [], [], [], []
    traces, summaries = [], []
    times, work = Counter(), Counter()
    width = max(len(a) for a, _, _ in parts)
    for offset in range(0, width, size):
        batch = [
            (
                a[offset : offset + size],
                pages,
                paused + len(a) - len(a[offset : offset + size]),
            )
            for a, pages, paused in parts
        ]
        item = full if width <= size else price(batch)
        if item is None:
            return None
        row = item["_profile"]
        profiles.append([row])
        if "integrated" in item:
            summaries.append(item["integrated"])
        if "integrated_trace" in item:
            traces.append(item["integrated_trace"])
        program.extend(item["_program"])
        groups.append([x.id for a, _, _ in batch for x in a])
        times.update(item["ops_ms"])
        work.update(item["work"])
        if "ep" in item:
            experts.append(item["ep"])
        if item["peak_bytes"] > full["peak_bytes"]:
            full.update(peak_bytes=item["peak_bytes"], peak_stage=item["peak_stage"])
            if "integrated_memory" in item:
                full["integrated_memory"] = item["integrated_memory"]
    full.pop("_profile")
    if cuda:
        full["_program"] = program
    else:
        full.pop("_program")
    report = simulate(profiles, 1)
    if summaries:
        report["micro_summaries"] = summaries
    if traces:
        report["micro_traces"] = traces
    report.update(
        groups=groups,
        serial_ms=sum(sum(x[0]) for x in profiles),
        expert_groups=experts,
        release_ms={
            key: t[0] for group, t in zip(groups, report["token_ms"]) for key in group
        },
    )
    full.update(ms=report["ms"], pipeline=report, ops_ms=dict(times), work=dict(work))
    return full
