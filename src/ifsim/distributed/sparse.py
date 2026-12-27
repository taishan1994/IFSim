"""Local DSA unions after global Top-K. Do not merge rows across owners."""
from math import ceil

from ifsim.hardware.core import Work
from ifsim.hardware.execution import _cost
from ifsim.operators.latent import sort_work
from ifsim.serving.schedule import Incompatible
from ifsim.operators.sparse import gather, local_runs, positions, rank_slice, sparse_groups, GroupCosts


def check_smem(profile, size):
    if profile and size > min(profile.smem_per_cta, profile.smem_per_sm):
        raise Incompatible("distributed DSA exceeds shared memory per CTA")


def reorder(rows, top, cfg, hw, profile, scenario):
    work, smem, scratch, shared, stages = sort_work(rows, top, cfg.dsa_sort)
    check_smem(profile, shared)
    cost = _cost(work, hw, profile, scenario, work.flops, work.hbm_bytes, work.hbm_bytes, smem)
    stats = dict(sort_items=rows*top, sort_ops=work.flops, sort_bytes=work.hbm_bytes,
                 sort_stages=stages, shared_per_cta=shared, workspace_bytes=scratch)
    return "index_sort", work, stats, cost


def accesses(first, q, stride, owner, ranks, window, top, cfg, width, decode, block, splits):
    if not decode and cfg.dsa_layout != "scattered":
        return sparse_groups(first-1, q, window, top, cfg, width,
                             stride=stride, owner=owner, ranks=ranks)
    result = GroupCosts()
    for end in range(first, first+q*stride, stride):
        count = min(end, window, top)
        if cfg.dsa_layout == "scattered" and count < min(end, window):
            # Unknown IDs: balanced rows, no coalescing or cross-query reuse.
            size = len(range(owner, count-int(decode), ranks))
            segments, padding = size, size*(-width % (cfg.dsa_transaction_bytes or 1))
        else:
            runs = local_runs(positions(end, window, top, cfg.dsa_layout, cfg.dsa_sinks), owner, ranks)
            total = sum(hi-lo for lo, hi in runs)
            size = total-int(decode and (end-1) % ranks == owner)
            segments = padding = 0
            for i in range(splits):
                lo = i*total//splits
                hi = min(size, (i+1)*total//splits)
                if hi > lo:
                    n, extra = gather(rank_slice(runs, lo, hi), width, cfg.dsa_transaction_bytes,
                                      block if decode and cfg.paged else 0)
                    segments += n
                    padding += extra
        result.loaded += size
        result.tiles += ceil(size/cfg.kv_tile)
        if cfg.gather_enabled:
            result.segments += segments
            result.extra += padding
    result.unique = result.loaded
    result.unique_extra = result.extra
    result.updates = result.tiles
    return result


def distributed_core(*, cfg, b, heads, q, first, stride, pairs, window, top, decode, dq, dv,
                     width, block, splits, fixed, stats, hw, profile, scenario):
    """Select the slowest complete local path, including metadata and barriers."""
    bh = b*heads
    ranks = len(pairs)
    rows = 1 if decode else cfg.dsa_fusion
    groups = ceil(q/rows)
    kt = cfg.kv_tile
    shared = 2*(rows*dq+kt*(dq if decode else dq+dv))
    if rows > 1:
        shared += 4*(kt+rows)+ceil(rows*kt/8)
    check_smem(profile, shared)
    ctas = bh*groups*splits
    saturation = cfg.saturation_ctas or (profile.sms if profile else 1)
    parallel = min(1, ctas/saturation) if decode else 1
    paths = []
    for rank, n in enumerate(pairs):
        if not n:
            continue
        g = accesses(first, q, stride, rank, ranks, window, top, cfg, width, decode, block, splits)
        segments = bh*g.segments
        extra = bh*g.extra
        owners = b if decode else bh
        unique = owners*g.unique
        compulsory = unique*width
        loads = bh*g.loaded*width
        overfetch = min(extra, owners*g.unique_extra)
        miss = 1-scenario.l2_reuse
        overfetch += miss*(extra-overfetch)
        ids = 4*b*n
        ops, mask, smem, barriers = bh*g.merge_ops, 0, 0, 0
        union = None
        packed = 0
        if rows > 1 and cfg.dsa_fusion_mode != "basic":
            build = cfg.dsa_fusion_mode == "materialized"
            owners = b if build else bh
            mask = bh*g.mask_tests
            smem = 2*owners*(4*g.loaded+g.masks+4*n)
            barriers = 2*g.max_tiles*(ceil(owners*groups/profile.sms) if profile else 1)
            if build:
                packed = b*(4*g.loaded+g.masks+4*(groups+1))
                data = Work(b*g.merge_ops, ids+packed, scalar=True)
                estimate = _cost(data, hw, profile, scenario, data.flops, data.hbm_bytes,
                                 data.hbm_bytes, smem)
                wait = barriers*cfg.dsa_barrier_ns/1000
                estimate["us"] += wait
                info = dict(fusion_ops=data.flops, fusion_smem_bytes=smem, union_bytes=packed,
                            fusion_barriers=barriers, fusion_stall_us=wait, workspace_bytes=packed)
                union = ("dsa_union", data, info, estimate)
                ops = smem = barriers = 0
                ids = packed
        padded = bh*(ceil(n/kt) if decode else g.tiles*rows)*kt
        logical = bh*n
        traffic = fixed+compulsory+ids+miss*(loads-compulsory+ids*(heads-1))+overfetch
        scalar = 4*logical+ops+mask+(bh*q*dv if ranks == 1 else 0)
        core = Work(2*padded*(dq+dv), traffic,
                    special=(("exp", logical), ("reciprocal", bh*q if ranks == 1 else 0)))
        cost = _cost(core, hw, profile, scenario, core.flops, traffic, fixed+loads+extra+ids*heads,
                     smem+4*bh*(q*dq*splits+g.loaded*(dq if decode else dq+dv)),
                     scalar_ops=scalar, parallel=parallel)
        latency = ceil(segments/cfg.dsa_gather_parallelism)*cfg.dsa_gather_latency_ns/1000
        if segments:
            cost["resource_us"]["gather"] = latency
            if latency > cost["us"]:
                cost.update(us=latency, dominant="gather")
        stall = barriers*cfg.dsa_barrier_ns/1000
        cost["us"] += stall
        detail = dict(stats, owner=rank, pairs=logical, padded_pairs=padded, kv_tiles=padded//(rows*kt),
                      scalar_ops=scalar, ctas=ctas, parallel_fraction=parallel, shared_per_cta=shared,
                      kv_load_bytes=loads, kv_loaded_rows=bh*g.loaded, history_read_bytes=compulsory if decode else 0,
                      fusion_saved_rows=0 if decode else bh*(n-g.loaded), fusion_rows=rows, fusion_ops=ops,
                      fusion_mask_ops=mask, fusion_smem_bytes=smem, fusion_barriers=barriers,
                      fusion_stall_us=stall, gather_segments=segments, gather_latency_us=latency,
                      gather_hbm_extra=overfetch, gather_l2_extra=extra, gather_metadata_bytes=ids,
                      workspace_bytes=stats["workspace_bytes"]+packed)
        paths.append((cost["us"]+(union[3]["us"] if union else 0), core, detail, cost, union))
    _, core, detail, cost, union = max(paths, key=lambda x: x[0])
    detail["owner_us"] = [0.]*ranks
    for elapsed, _, info, _, _ in paths:
        detail["owner_us"][info["owner"]] = elapsed
    detail["workspace_bytes"] = max(x[2]["workspace_bytes"] for x in paths)
    return core, detail, cost, union
