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
    from ifsim.planner.integration import current
    from ifsim.execution_engine import auxiliary

    integration = current()
    resources = auxiliary.resolve(gpu, o) if integration else None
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
        if integration:
            ops = auxiliary.vision_ops(
                p.batch * images,
                patches,
                patch,
                dim,
                depth,
                p.batch * inserted,
                m.hidden,
            )
            report["vision"] = auxiliary.quote(ops, resources, integration, "prefill")
            vision_ms = report["vision"]["ms"]
            scratch[0] = max(workspace, 2 * p.batch * inserted * m.hidden)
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
        locations = []
        if "stage" in a:
            locations.append(placement(a))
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
                if count_i:
                    locations.append(i)
        for idx, t in enumerate([count * o.get("prompt", 512), count]):
            time = max(
                size * t / (gpu.bf16 * 1e9),
                (size + 2 * t * (k + n + 2 * rank) * copies) / (gpu.bandwidth * 1e6),
            )
            if integration:
                phase = "decode" if idx else "prefill"
                info = auxiliary.quote(
                    auxiliary.adapter_ops(t, k, rank, n, copies),
                    resources,
                    integration,
                    phase,
                )
                report.setdefault("adapters", {}).setdefault(a["id"], {})[phase] = info
                time = info["ms"]
                for stage in locations:
                    scratch[stage] = max(scratch[stage], 2 * t * rank)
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
            type(m)(**draft["model"])
            if isinstance(draft["model"], dict)
            else draft["model"],
            replace(p, pp=1),
            device=gpu,
            prompt=o.get("prompt", 512),
            output=o.get("output", 128),
            reserve=0,
            dtype=draft.get("dtype", "bf16"),
            **(
                {
                    k: o[k]
                    for k in (
                        "performance_model",
                        "execution_profile",
                        "scenario",
                        "exact_decode",
                    )
                    if k in o
                }
                if integration
                else {}
            ),
        )
        extra[stage] += aux.peak.weights
        weights += aux.peak.weights
        cache[stage] += aux.peak.cache
        scratch[stage] = max(scratch[stage], aux.peak.activation)
        pre += aux.ttft_ms
        dec += aux.tpot_ms or 0
        report["draft"] = dict(stage=stage, prefill=aux.ttft_ms, decode=aux.tpot_ms)
    report.update(stage_weights=extra, stage_workspace=scratch, stage_cache=cache)
    bandwidth = gpu.bandwidth
    if integration and integration.events:
        bandwidth *= 1 - integration.events.hbm_reserved
    load_ms = loaded / (min(load_gbs, bandwidth) * 1e6)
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
    if draft and integration and aux.decode_intervals and out.decode_intervals:
        out = replace(
            out,
            decode_intervals=tuple(
                t - aux.tpot_ms + dt
                for t, dt in zip(out.decode_intervals, aux.decode_intervals)
            ),
        )
    stages = tuple(
        replace(
            s,
            weights=s.weights + extra[i],
            activation=max(s.activation, scratch[i]),
            cache=s.cache + cache[i],
        )
        for i, s in enumerate(out.stages)
    )
    if integration and integration.arena:
        from ifsim.execution_engine.reservation import reprice

        return reprice(out, stages)
    return replace(
        out, stages=stages, fits=all(s.total <= gpu.gib * 2**30 for s in stages)
    )
