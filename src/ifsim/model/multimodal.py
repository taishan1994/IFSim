"""Image patches, shared model inventory and batched low-rank adapters."""

from dataclasses import replace
from math import ceil

from ifsim.hardware.core import dimensions, positive
from ifsim.serving.schedule import Incompatible
from ifsim.execution_engine.accounting import charge, device


def apply(r, m, o, vision=None, adapters=(), models=(), load_gbs=32, draft=None):
    from ifsim.planner import predict

    p = r.plan
    if p.ep * p.prefill_ranks != 1:
        raise Incompatible("multimodal inventory requires EP1 and local attention")
    positive(load=load_gbs)
    gpu = device(o)
    original = r
    extra = [0] * p.pp
    cache = [0] * p.pp
    scratch = [0] * p.pp

    def placement(item):
        i = item.get("stage", 0)
        if type(i) is not int or not 0 <= i < p.pp:
            raise ValueError("invalid inventory stage")
        return i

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
        extra[0] += 2 * params
        flops = (
            images
            * p.batch
            * (2 * patches * (params - dim * m.hidden) + 4 * depth * patches**2 * dim)
            + 2 * p.batch * inserted * dim * m.hidden
        )
        workspace = 2 * p.batch * images * patches * dim * 4
        scratch[0] = workspace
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
        if "stage" in a:
            extra[placement(a)] += size
        else:
            layout = o.get("_layers")
            depths = layout.get("depths") if isinstance(layout, dict) else None
            for i in range(p.pp):
                count_i = (
                    depths[i]
                    if depths and copies == m.layers
                    else copies // p.pp + int(i < copies % p.pp)
                )
                extra[i] += count_i * (size // copies)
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
            stage = placement(tensor if "stage" in tensor else item)
            key = ("weight", stage, tensor["id"])
            size = tensor["bytes"]
            dimensions(size=size)
            if key in stored:
                if stored[key] != size:
                    raise ValueError("shared allocation sizes disagree")
                continue
            stored[key] = size
            extra[stage] += size
            if item.get("cold"):
                loaded += size
    weights += sum(stored.values())
    if draft:
        stage = placement(draft)
        # A colocated auxiliary forward per target token, no assumed acceptance gain.
        aux = predict(
            draft["model"],
            replace(p, pp=1),
            device=gpu,
            prompt=o.get("prompt", 512),
            output=o.get("output", 128),
            reserve=0,
            dtype=draft.get("dtype", "bf16"),
        )
        extra[stage] += aux.peak.weights
        weights += aux.peak.weights
        cache[stage] += aux.peak.cache
        scratch[stage] = max(scratch[stage], aux.peak.activation)
        pre += aux.ttft_ms
        dec += aux.tpot_ms or 0
        report["draft"] = dict(stage=stage, prefill=aux.ttft_ms, decode=aux.tpot_ms)
    report.update(stage_weights=extra, stage_workspace=scratch, stage_cache=cache)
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
    stages = tuple(
        replace(
            s,
            weights=s.weights + extra[i],
            activation=max(s.activation, scratch[i]),
            cache=s.cache + cache[i],
        )
        for i, s in enumerate(out.stages)
    )
    return replace(
        out, stages=stages, fits=all(s.total <= gpu.gib * 2**30 for s in stages)
    )
