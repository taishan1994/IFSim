"""Independent physical address runs for one already logical-billed operation."""

from math import ceil
from .sparse import positions, rank_slice


def page_runs(intervals, block, mapping):
    """Map a shard's virtual rows into maximal contiguous physical intervals."""
    result = []
    for lo, hi in intervals:
        while lo < hi:
            page, offset = divmod(lo, block)
            width = min(block-offset, hi-lo)
            if mapping and page >= len(mapping):
                raise ValueError("page_map does not cover the selected KV rows")
            start = (mapping[page] if mapping else page)*block + offset
            if result and result[-1][1] == start:
                result[-1] = result[-1][0], start + width
            else:
                result.append((start, start + width))
            lo += width
    return result


def rank_runs(runs,shards,block,mapping):
    # Block-cyclic owner. Physical page IDs are local to each memory controller.
    from .sparse import merge
    per_rank=[[] for _ in range(shards)]
    for a,b in runs:
        while a<b:
            page,offset=divmod(a,block)
            width=min(b-a,block-offset)
            start=(page//shards)*block+offset
            per_rank[page%shards].append((start,start+width))
            a+=width
    return [page_runs(merge(group),block,mapping) for group in per_rank]


def descriptor(op, m, plan, span, info, block, attn, cfg):
    batch, length, decode, offset = span
    history = length-1 if decode else offset
    data = info or {}
    fields = {k: data[k] for k in ("page_bytes", "gather_metadata_bytes", "index_id_bytes",
                                    "gather_hbm_extra", "kv_scale_bytes", "workspace_bytes",
                                    "splits", "kv_tiles", "index_score_bytes") if data.get(k)}
    if op.name == "tree_attention":
        ancestors = sum(n * min(i+1, m.index_top or i+1, m.window or i+1)
                        for i, n in enumerate((1, *op.tree)))
        fields.update(tree_nodes=sum(op.tree)+1, tree_offsets=4*batch*(length+1),
                      tree_ids=4*batch*ancestors)
    if op.name in ("attention", "mla_decode", "mla_prefill", "latent_read", "tree_attention", "index_score"):
        end = history+1
        window = m.window or end
        k = end if op.name == "index_score" else m.index_top or end
        selected = min(end, window, k)
        if selected < min(end, window) and attn.dsa_layout == "scattered":
            # No physical index list was supplied. Use the analytic separated-run case.
            runs = [(i, i+1) for i in range(selected-1)]
            fields["scattered"] = True
        else:
            runs = [(a, min(b, history)) for a,b in positions(end,window,selected,attn.dsa_layout,attn.dsa_sinks)
                    if a < history]
        n = sum(b-a for a,b in runs)
        shards = plan.kv_ranks if decode else plan.prefill_ranks
        if cfg.selected_positions and op.name!="index_score" and n and m.index_top:
            from .sparse import merge
            valid=[a for a in cfg.selected_positions if end-window<=a<history]
            if len(valid)>=n:
                runs=merge((a,a+1) for a in valid[-n:])
                fields["explicit_positions"]=True
        if cfg.rank_pages or fields.get("explicit_positions"):
            fields["rank_runs"]=rank_runs(runs,shards,block,cfg.page_map)
        if shards > 1:
            runs = list(rank_slice(runs, 0, ceil(n / shards)))
        if attn.paged:
            runs = page_runs(runs, block, cfg.page_map)
        fields.update(runs=runs, batch=batch, shards=shards, history=history)
    return fields


def resolve(x, nxt, cfg, tx, stats, baseline, weights, previous=None):
    """Partition existing bytes; only padding and explicit accumulator spills are new."""
    d, op = x.demand, x.op
    detail = d.addresses or {}
    unit = tx.sector
    portions = []
    remaining = op.hbm
    spill = 0

    def take(role, amount, *, issued=None):
        nonlocal remaining
        if amount <= 0 or remaining <= 0:
            return 0
        n = min(amount, remaining)
        rounded = unit*ceil((n+tx.offset % unit)/unit)
        if issued is not None and n == amount:
            rounded = max(n, issued)
        portions.append(dict(region=role, logical=n, issued=rounded))
        remaining -= n
        return rounded

    if d.matrix:
        m, k, n, copies, active = op.shape
        q = d.precision
        output = m*n*cfg.accumulator_bytes
        if cfg.accumulator_splits > 1:
            if cfg.accumulator_splits > k:
                raise ValueError("accumulator splits exceed K")
            spill = 2 * (cfg.accumulator_splits-1) * output
            x.detail["accumulator_bytes"] = output
            key = f"accumulator_peak_{x.stage}"
            stats[key] = max(stats[key], output)
            stats["spill_bytes"] += spill
        if q and q.weight not in ("bf16", "fp16") and x.detail.get("fusion") != "prologue":
            packed = x.detail.get("fusion") == "conversion"
            weights = 0
            if not q.native and q.mode == "separate" and not packed:
                weights = take("expanded_weight", 2*k*n*active)
            else:
                for tag, amt in zip(("weight", "scale", "zero"), q.storage(k, n)):
                    weights += take(tag, amt*active)
            if q.native and q.mode == "separate" and not packed:
                for tag, amt in zip(("activation", "activation_scale"), q.activation_storage(m,k)):
                    take(tag, amt)
            else:
                take("activation", 2*m*k)
            take("output", 2*m*n if x.detail.get("fusion") != "gate" else m*n)
            if active != copies or copies != 1:
                weights = 0
    elif op.name.endswith((".quantize", ".dequantize")) and nxt and nxt.demand and nxt.demand.precision:
        m, k, n, _, active = nxt.op.shape
        q = nxt.demand.precision
        if op.name.endswith(".dequantize"):
            for tag, amt in zip(("weight", "scale", "zero"), q.storage(k, n)):
                take(tag, amt*active)
            take("expanded_weight", 2*k*n*active)
        else:
            take("source", 2*m*k)
            for tag, amt in zip(("activation", "activation_scale"), q.activation_storage(m,k)):
                take(tag, amt)
    elif op.name == "split_kv_reduce" and previous and previous.demand:
        take("partial_read", (previous.demand.addresses or {}).get("workspace_bytes", 0))
    elif detail:
        for key in ("page_bytes", "tree_offsets", "tree_ids", "index_score_bytes"):
            take(key, detail.get(key, 0))
        take("indices", detail.get("gather_metadata_bytes", detail.get("index_id_bytes", 0)))
        if detail.get("splits", 1) > 1:
            take("partial_store", detail.get("workspace_bytes", 0))
        runs = detail.get("runs", ())
        n = sum(b-a for a,b in runs)
        amount = min(remaining, d.history_bytes)
        if n and amount:
            copies = detail["batch"]
            row = amount / (n*copies)
            if "rank_runs" in detail:
                loads=[copies*sum(unit*ceil(((a*row+tx.offset)%unit+(b-a)*row)/unit)
                                  for a,b in group) for group in detail["rank_runs"]]
                rank=loads.index(max(loads))
                runs=detail["rank_runs"][rank]
                x.detail.update(rank_history_bytes=loads,critical_kv_rank=rank)
                paid=detail.get("gather_hbm_extra",0)
                take("rank_history",amount+paid,issued=max(amount+paid,loads[rank]))
            elif detail.get("gather_hbm_extra"):
                # The sparse kernel has already paid for random transactions.
                take("gather", amount+detail["gather_hbm_extra"], issued=amount+detail["gather_hbm_extra"])
            else:
                issued = copies*sum(unit*ceil(((a*row+tx.offset) % unit+(b-a)*row)/unit)
                                    for a,b in runs)
                take("history", amount, issued=issued)
            x.detail["kv_runs"] = runs
            x.detail["kv_shards"] = detail["shards"]
        elif detail.get("kv_scale_bytes"):
            take("kv_scale", detail["kv_scale_bytes"])
    if not portions:
        take("base", remaining, issued=baseline)
    else:
        take("other", remaining)
    issued = max(baseline, sum(row["issued"] for row in portions))
    gap = issued - sum(row["issued"] for row in portions)
    if gap:
        portions.append(dict(region="layout_padding", logical=0, issued=gap))
    if spill:
        whole = 2*(cfg.accumulator_splits-1)*unit*ceil(output/unit)
        issued += whole
        portions.append(dict(region="spill", logical=spill, issued=whole))
    x.detail["accesses"] = portions
    stats.update(access_kernels=1, access_regions=len(portions), access_extra_bytes=issued-baseline)
    return issued, weights
