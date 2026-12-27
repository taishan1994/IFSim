"""Image patches, shared model inventory and batched low-rank adapters."""

from dataclasses import replace
from math import ceil

from ifsim.hardware.core import dimensions, positive
from ifsim.serving.schedule import Incompatible
from ifsim.execution_engine.accounting import charge, device


def apply(r, m, o, vision=None, adapters=(), models=(), load_gbs=32):
    from ifsim.planner import predict

    p = r.plan
    if p.pp * p.ep * p.prefill_ranks != 1:
        raise Incompatible("multimodal inventory requires a single local stage")
    positive(load=load_gbs)
    gpu = device(o)
    original = r
    pre = dec = vision_ms = 0.0
    weights = loaded = patches = inserted = workspace = 0
    report = {}
    if vision:
        if r.extensions:
            raise ValueError("vision input must be expanded before other experiments")
        h, w, patch, dim, depth = [
            vision[k] for k in ("height", "width", "patch", "hidden", "layers")
        ]
        images = vision.get("images", 1)
        merge = vision.get("merge", 1)
        dimensions(
            h=h, w=w, patch=patch, dim=dim, depth=depth, images=images, merge=merge
        )
        rows = ceil(h / patch)
        cols = ceil(w / patch)
        patches = rows * cols
        inserted = images * ceil(rows / merge) * ceil(cols / merge)
        params = 3 * patch * patch * dim + depth * 12 * dim * dim + dim * m.hidden
        weights += 2 * params
        flops = (
            images
            * p.batch
            * (2 * patches * (params - dim * m.hidden) + 4 * depth * patches**2 * dim)
            + 2 * p.batch * inserted * dim * m.hidden
        )
        workspace = 2 * p.batch * images * patches * dim * 4
        vision_ms = max(
            flops / (gpu.bf16 * 1e9),
            (weights + workspace * depth) / (gpu.bandwidth * 1e6),
        )
        pre += vision_ms
        o = dict(o, prompt=o.get("prompt", 512) + inserted)
        r = predict(m, p, **o)
    active = 0
    stored = {}
    for a in adapters:
        rank = a["rank"]
        count = a.get("requests", 1)
        k = a.get("input", m.hidden)
        n = a.get("output", m.hidden)
        copies = a.get("copies", m.layers)
        dimensions(rank=rank, count=count, k=k, n=n, copies=copies)
        active += count
        size = 2 * copies * rank * (k + n)
        key = ("adapter", a["id"])
        if key in stored:
            raise ValueError("group requests by adapter id")
        stored[key] = size
        for idx, t in enumerate([count * o.get("prompt", 512), count]):
            time = max(
                size * t / (gpu.bf16 * 1e9),
                (size + 2 * t * (k + n + 2 * rank) * copies) / (gpu.bandwidth * 1e6),
            )
            if idx:
                dec += time
            else:
                pre += time
        if a.get("cold"):
            loaded += size
    if active > p.batch:
        raise Incompatible("adapter requests exceed local batch")
    for item in models:
        for tensor in item["tensors"]:
            key = ("weight", tensor["id"])
            size = tensor["bytes"]
            dimensions(size=size)
            if key in stored:
                if stored[key] != size:
                    raise ValueError("shared allocation sizes disagree")
                continue
            stored[key] = size
            if item.get("cold"):
                loaded += size
    weights += sum(stored.values())
    load_ms = loaded / (min(load_gbs, gpu.bandwidth) * 1e6)
    report.update(
        patches_per_image=patches,
        inserted_tokens=inserted,
        vision_ms=vision_ms,
        added_weights=weights,
        loaded_bytes=loaded,
        load_ms=load_ms,
        active_requests=active,
        text_only_ttft_ms=original.ttft_ms,
    )
    out = charge(r, o, "multimodal", report, pre + load_ms, dec)
    s = out.stages[0]
    s = replace(s, weights=s.weights + weights, activation=max(s.activation, workspace))
    return replace(out, stages=(s,), fits=s.total <= gpu.gib * 2**30)
