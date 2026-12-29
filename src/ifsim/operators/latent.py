"""Tiled reconstructed MLA, absorbed MLA and replicated sparse indexer."""
from math import ceil

from ifsim.operators.attention import AttentionConfig, split_reduction
from ifsim.hardware.core import Work, dimensions
from ifsim.hardware.execution import Scenario, _cost
from ifsim.operators.sparse import causal_count, gather, page_count, positions, rank_slice, sparse_groups
from ifsim.serving.schedule import Incompatible


def sort_work(sort_rows, top, mode):
    items = sort_rows*top
    if mode == "bitonic":
        levels = (top-1).bit_length()
        padded_ids = 1 << levels
        stages = levels*(levels+1)//2
        exchanges = sort_rows*(padded_ids//2)*stages
        # One compare and two selects. Scratch stays in CTA shared memory.
        shared_sort = 4*padded_ids
        sort = Work(3*exchanges, 8*items, scalar=True)
        temporary, local = 0, 16*exchanges+8*items
    else:
        # Four 8-bit stable passes over uint32 IDs, alternating two buffers.
        stages, shared_sort = 4, 4*256
        sort = Work(stages*(4*items+255*sort_rows), 8*items*stages, scalar=True)
        temporary, local = 4*items, stages*(16*items+8*256*sort_rows)
    return sort, local, temporary, shared_sort, stages


def latent_cost(model, batch, query, history, heads, hw, *, config=AttentionConfig(),
                decode=False, block=1, kv_width=2, kv_group_size=None,
                profile=None, scenario=None):
    """Per-layer local kernels keyed by operator. Projections and cache stores are separate."""
    m = model
    dimensions(batch=batch, query=query, heads=heads, block=block, latent=m.latent, kv_width=kv_width)
    if type(history) is not int or history < 0 or (decode and query != 1):
        raise ValueError("expected nonnegative history and a single Decode query")
    if not m.index_top and config.dsa_enabled:
        raise ValueError("position and fusion options require DSA")
    if config.backend == "ideal":
        raise ValueError("latent_cost requires tiled attention")
    if kv_group_size is not None:
        dimensions(kv_group_size=kv_group_size)
        if kv_width != 1:
            raise ValueError("KV scales require one-byte elements")
    scenario = scenario or Scenario()
    qt, kt = (1 if decode else config.q_tile), config.kv_tile
    end = history+query
    bh = batch*heads
    top = m.index_top
    window = m.window or end
    hist = min(history, window-1)
    length = min(end, window, top or end)
    splits = (min(config.splits or 4, ceil(length/kt))
              if decode and config.backend == "split_kv" else 1)
    result = {}

    def scale(d):
        return 2*ceil(d/kv_group_size) if kv_group_size else 0

    def price(name, work, l2, smem, scalar=0, parallel=1, *, segments=0, barriers=0, **stats):
        estimate = _cost(work, hw, profile, scenario, work.flops, work.hbm_bytes,
                         l2, smem, scalar_ops=scalar, parallel=parallel)
        if segments:
            latency = ceil(segments/config.dsa_gather_parallelism)*config.dsa_gather_latency_ns/1000
            stats.update(gather_segments=segments, gather_latency_us=latency)
            estimate["resource_us"]["gather"] = latency
            if latency > estimate["us"]:
                estimate.update(dominant="gather", us=latency)
        if barriers:
            stall = barriers*config.dsa_barrier_ns/1000
            stats.update(fusion_barriers=barriers, fusion_stall_us=stall)
            estimate["us"] += stall
        result[name] = work, estimate, dict(backend=config.backend, batch=batch, query=query,
                                            history=history, decode=decode, scalar_ops=scalar,
                                            parallel_fraction=parallel, **stats)

    def check_shared(size):
        if profile and size > min(profile.smem_per_cta, profile.smem_per_sm):
            raise Incompatible("latent attention tile exceeds shared memory per CTA")

    # Dense causal tiles are shared by the indexer and full reconstructed MLA.
    ranges = [(max(0, history+i+1-window), min(end, history+i+qt))
              for i in range(0, query, qt)]
    spans = [b-a for a, b in ranges]
    dense_tiles = sum(ceil(n/kt) for n in spans)
    candidates = causal_count(history, query, window)
    selected = candidates

    def pages_in(a, b):
        return (b-1)//block-a//block+1 if config.paged and b > a else 0

    pages = batch*pages_in(history, end)
    if not decode:
        pages += batch*pages_in(history-hist, history)

    if top:
        # One index-key stream per query tile. Scores are compact FP32 causal rows.
        ih, d = m.index_heads, m.index_dim
        check_shared(2*d*(qt+kt))
        sizes = [min(n, window, top) for n in range(history+1, end+1)]
        selected = sum(sizes)
        scores = batch*candidates
        picked = batch*selected
        index_pages = batch*sum(pages_in(a, history) for a, _ in ranges)
        base = 2*batch*query*ih*(d+1)+4*scores+index_pages*config.page_bytes
        past_rows = sum(max(0, history-a) for a, _ in ranges)
        new_rows = sum(spans)-past_rows
        keys = batch*(hist*(d*kv_width+scale(d))+query*2*d)
        loads = batch*(past_rows*(d*kv_width+scale(d))+2*d*new_rows)
        charged = hist+(past_rows-hist)*(1-scenario.l2_reuse)
        traffic = base+keys+(loads-keys)*(1-scenario.l2_reuse)
        aux = 2*d*batch*past_rows if kv_group_size else 0
        score = Work(2*batch*ih*d*dense_tiles*qt*kt, traffic, auxiliary_ops=aux)
        price("index_score", score, base+loads, 4*batch*d*(query*ih+sum(spans)),
              scalar=scores*(3*ih-1), index_candidates=scores, index_selected=picked,
              index_score_bytes=4*scores, page_lookups=index_pages,
              page_bytes=index_pages*config.page_bytes, kv_scale_bytes=batch*charged*scale(d),
              history_read_bytes=batch*hist*(d*kv_width+scale(d)))
        # Heap proxy: build by insertion, compare remaining entries, charge a
        # replacement path for each candidate. K == n needs no selection.
        comparisons = batch*sum((n-k)+n*k.bit_length() for i, k in enumerate(sizes, history+1)
                                if (n := min(i, window)) > k)
        selection = Work(comparisons, 4*scores+8*picked, scalar=True)
        price("index_topk", selection, selection.hbm_bytes, 0, index_comparisons=comparisons)

        # Top-K emits score/ID pairs. Only truncated rows need their IDs reordered.
        sort_rows = batch*max(0, end-max(history, top)) if window > top and top > 1 else 0
        if sort_rows and config.dsa_sort != "presorted":
            sort, local, temporary, shared_sort, stages = sort_work(sort_rows, top, config.dsa_sort)
            items = sort_rows*top
            check_shared(shared_sort)
            price("index_sort", sort, sort.hbm_bytes, local, sort_items=items,
                  sort_ops=sort.flops, sort_bytes=sort.hbm_bytes, sort_stages=stages,
                  workspace_bytes=temporary, shared_per_cta=shared_sort)

    rows = (1 if decode else config.dsa_fusion) if top else qt
    qdim = (m.latent if decode else m.nope)+m.rope
    out = m.latent if decode else m.value
    width = qdim if decode else qdim+out  # latent vector serves both K and V
    shared = 2*(rows*qdim+kt*width)
    if top and rows > 1:
        shared += 4*(kt+rows)+ceil(rows*kt/8)  # packed IDs, cursors and bit masks
    check_shared(shared)
    merge_ops = saved = segments = extra = unique_extra = 0
    fusion_smem = mask_ops = barriers = 0
    materialized = rows > 1 and top and config.dsa_fusion_mode == "materialized"
    unit = config.dsa_transaction_bytes or 1
    scratch = 4*bh*splits*(out+2) if splits > 1 else 0
    original_ids = ids = 4*batch*selected if top else 0
    scales = aux = historical = 0
    if decode:
        bounds = [i*length//splits for i in range(splits+1)]
        tiles = sum(ceil((b-a)/kt) for a, b in zip(bounds, bounds[1:]))
        updates = tiles
        # Include the current token in the selected set, supplied on chip.
        past = length-1
        if config.paged or (top and config.gather_enabled):
            runs = positions(end, window, length, config.dsa_layout, config.dsa_sinks)
            for a, b in zip(bounds, bounds[1:]):
                b = min(b, past)
                if b <= a:
                    continue
                scattered = top and length < hist+1 and config.dsa_layout == "scattered"
                if config.paged:
                    touched = (min(b-a, pages_in(history-hist, history)) if scattered
                               else page_count(runs, a, b, block))
                    pages += bh*touched
                if top and config.gather_enabled:
                    row_bytes = qdim*kv_width+scale(qdim)
                    if scattered:
                        count, padding = b-a, (b-a)*(-row_bytes % unit)
                    else:
                        count, padding = gather(rank_slice(runs, a, b), row_bytes, unit,
                                                block if config.paged else 0)
                    segments += bh*count
                    extra += bh*padding
                    unique_extra += batch*padding
        historical = batch*past*(qdim*kv_width+scale(qdim))
        loads = heads*historical
        compulsory = historical
        scales = batch*past*scale(qdim)*(1+(heads-1)*(1-scenario.l2_reuse))
        aux = 2*bh*past*qdim if kv_group_size else 0
        loaded_rows = bh*past
    else:
        if not top:
            tiles, loaded, unique = dense_tiles, sum(spans), hist+query
            updates = sum((n-1-a)//kt-(max(a, n-window)-a)//kt+1
                          for i, (a, b) in enumerate(ranges)
                          for n in range(history+i*qt+1, b+1))
        elif config.dsa_layout == "scattered":
            tiles = updates = sum(ceil(k/kt) for k in sizes)
            loaded = selected
            # A non-truncating selection visits the entire causal window.
            # CTA reads remain in L2, but only the union is compulsory in HBM.
            unique = hist+query if top >= min(end, window) else selected
            if config.gather_enabled:
                for end_i, k in enumerate(sizes, history+1):
                    if min(end_i, window) > k:
                        count, padding = k, k*(-2*width % unit)
                    else:
                        count, padding = gather([(end_i-k, end_i)], 2*width, unit)
                    segments += bh*count
                    extra += bh*padding
                unique_extra = extra
        else:
            group = sparse_groups(history, query, window, top, config, 2*width)
            loaded, unique = group.loaded, group.unique
            tiles, updates, merge_ops = group.tiles, group.updates, group.merge_ops
            saved = bh*(selected-loaded)
            segments, extra, unique_extra = bh*group.segments, bh*group.extra, bh*group.unique_extra
            if rows > 1 and config.dsa_fusion_mode != "basic":
                groups = ceil(query/rows)
                owners = batch if materialized else bh
                waves = ceil(owners*groups/profile.sms) if profile else 1
                barriers = 2*group.max_tiles*waves
                mask_ops = bh*group.mask_tests
                fusion_smem = 2*owners*(4*loaded+group.masks+4*selected)
                if materialized:
                    packed = batch*(4*loaded+group.masks+4*(groups+1))
                    union = Work(batch*merge_ops, ids+packed, scalar=True)
                    price("dsa_union", union, union.hbm_bytes, fusion_smem, barriers=barriers,
                          fusion_ops=union.flops, fusion_smem_bytes=fusion_smem,
                          union_bytes=packed, workspace_bytes=packed)
                    # Heads now read packed metadata instead of the Top-K input lists.
                    ids, merge_ops, fusion_smem, barriers = packed, 0, 0, 0
        loaded_rows = bh*loaded
        loads = 2*loaded_rows*width
        compulsory = 2*bh*unique*width

    padded = bh*tiles*rows*kt
    pairs = bh*selected
    merges = bh*(updates-query*splits)
    scalar = bh*merge_ops+mask_ops+4*pairs+(out+3)*merges+(0 if scratch else bh*query*out)
    fixed = 2*bh*query*qdim*splits+(scratch or 2*bh*query*out)+pages*config.page_bytes
    hbm = fixed+ids+compulsory+(1-scenario.l2_reuse)*(loads-compulsory+ids*(heads-1))
    overfetch = unique_extra+(1-scenario.l2_reuse)*(extra-unique_extra)
    hbm += overfetch
    l2 = fixed+loads+ids*heads+extra
    smem = 4*(bh*query*qdim*splits+loaded_rows*width)+fusion_smem
    core = Work(2*padded*(qdim+out), hbm, auxiliary_ops=aux,
                special=(("exp", pairs+merges), ("reciprocal", 0 if scratch else bh*query)))
    ctas = bh*ceil(query/rows)*splits
    saturation = config.saturation_ctas or (profile.sms if profile else 1)
    parallel = min(1, ctas/saturation) if decode else 1
    price("mla_decode" if decode else "mla_prefill", core, l2, smem, scalar, parallel,
          segments=segments, barriers=barriers, gather_hbm_extra=overfetch, gather_l2_extra=extra,
          fusion_mask_ops=mask_ops, fusion_smem_bytes=fusion_smem,
          pairs=pairs, padded_pairs=padded, kv_tiles=bh*tiles, online_updates=bh*updates,
          page_lookups=pages, page_bytes=pages*config.page_bytes, kv_load_bytes=loads,
          kv_scale_bytes=scales, history_read_bytes=historical, splits=splits,
          fusion_rows=rows if top else 1, fusion_saved_rows=saved, fusion_ops=bh*merge_ops,
          kv_loaded_rows=loaded_rows, window=m.window,
          workspace_bytes=scratch, shared_per_cta=shared, ctas=ctas, index_id_bytes=original_ids, gather_metadata_bytes=ids)
    if scratch:
        reduction = split_reduction(bh, splits, out)
        price("split_kv_reduce", reduction, reduction.hbm_bytes, 0)
    return result
