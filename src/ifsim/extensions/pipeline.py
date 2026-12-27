"""Forward-only stage queues with autoregressive feedback."""

from dataclasses import replace
from heapq import heappush, heappop
from ..cuda import CudaConfig
from ..core import dimensions, positive
from .engine import charge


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
        events.append(dict(micro=i, token=j, stage=k, start_ms=start, end_ms=end, wait_ms=start - ready))
        if k + 1 < len(free):
            heappush(q, (end, i, j, k + 1))
        else:
            tokens[i].append(end)
            if j + 1 < steps:
                heappush(q, (end, i, j + 1, 0))
    return dict(ms=max(free), token_ms=tokens, events=events, bubble=1 - busy / (len(free) * max(free)))


def apply(r, m, o, batches, prefill=None, decode=None):
    from ..planner import predict

    p = r.plan
    steps = o.get("output", 128)
    if sum(batches) != p.batch or not batches or o.get("decode_batch"):
        raise ValueError("partition the foreground batch only")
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
            else CudaConfig(**dict(cuda, kernel_trace=True))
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
                if not is_dec and 0 <= op["layer"] < m.layers and op["op"] != "pipeline":
                    layers[op["layer"]] += op["isolated_ms"]
            if is_dec:
                dec.append(row)
        first[0] += x.ttft_ms - sum(first)
        if min(first) < -1e-8:
            raise ValueError("unsupported overlapping stage accounting")
        if b == max(batches):
            load, bounds = balance(layers, p.pp)
            recommendation = dict(layer_ends=bounds, peak_prefill_layer_ms=load)
        if len(dec) != steps - 1 and steps > 1:
            from statistics import mean

            dec = [[mean(x) for x in zip(*dec)]] * (steps - 1)
        profiles[b] = [first] + dec
    report = simulate([profiles[b] for b in batches], steps)
    report.update(batches=batches, proposed_split=recommendation)
    times = [max(t) for t in zip(*report["token_ms"])]
    gaps = [b - a for a, b in zip(times, times[1:])]
    out = charge(
        r, o, "pipeline", report, times[0] - r.ttft_ms, sum(gaps) / max(1, len(gaps)) - (r.tpot_ms or 0)
    )
    return replace(out, decode_intervals=tuple(gaps))
