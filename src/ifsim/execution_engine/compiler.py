"""Compile the same per-layer pricing program for static, packed and speculative calls."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, log2

from ifsim.operators.moe import grouped_cost
from ifsim.operators.latent import latent_cost
from ifsim.operators.attention import attention_cost
from ifsim.operators.hybrid_kernels import causal_conv1d, chunk_gated_delta_rule
from ..operators.blocks import (
    Op,
    kv_heads,
    layer,
    packed_layer,
    lm_head,
    vocab_parallel_embedding,
)
from ifsim.distributed.context_kv import sharded_ops
from ifsim.distributed.context_layout import hidden_ms
from ifsim.distributed.context import context_ops
from ifsim.execution_engine.cuda import ordered
from ifsim.hardware.residency import attention_grid
from ifsim.hardware.device import WIDTH
from ifsim.hardware.core import Work
from ifsim.hardware.execution import kernel_cost
from ifsim.operators.kernels import rmsnorm, p2p

from ifsim.operators.precision import quantized_linear, kv_width
from ifsim.operators.engram import cost as engram_cost


def cache_conversion(op, m, p, seq, decode, group, history=0):
    """One FP16 scale per local group, including tails."""
    cols = m.latent + m.rope if m.latent else m.dim
    vectors = p.batch if m.latent else 2 * p.batch * kv_heads(m, p)
    writes = reads = 0
    if m.latent and m.window:
        history = min(history, m.window - 1)
        if decode:
            seq = min(seq, m.window)
    if op.name == "cache_store" or (
        op.name in ("attention", "tree_attention") and not decode
    ):
        writes = vectors * (1 if decode else ceil(seq / p.kv_ranks))
        if op.name in ("attention", "tree_attention"):
            reads = vectors * (min(history, m.window - 1) if m.window else history)
    elif op.name == "latent_read":
        reads = vectors * history
    elif op.name == "attention" and decode:
        reads = vectors * (min(seq, m.window or seq) - 1)
    elif op.name == "mla_decode":
        reads = vectors * (
            min(seq, m.index_top or seq) - 1
            if m.window
            else min(seq - 1, m.index_top or seq - 1)
        )
    elif op.name == "index_score":
        cols = m.index_dim
        reads = p.batch * (seq - int(not m.window) if decode else seq + history)
    else:
        return op
    aux = (4 * writes + 2 * reads) * cols
    scales = 2 * (writes + reads) * ceil(cols / group)
    if op.name == "cache_store" and m.index_dim:
        aux += 4 * writes * m.index_dim
        scales += 2 * writes * ceil(m.index_dim / group)
    return replace(
        op,
        work=replace(op.work, auxiliary_ops=aux, hbm_bytes=op.work.hbm_bytes + scales),
    )


@dataclass
class Ledger:
    """Per-prediction mutable allocation and shape state, never shared across calls."""

    states: dict
    storage: dict
    used: set
    audit: list | None
    layer_usage: dict


def compile_phase(
    ledger,
    *,
    graph,
    integration,
    model,
    p,
    sm,
    quiet,
    w,
    detailed,
    groups,
    custom,
    kv_dtype,
    routing,
    chunk,
    fused_swiglu,
    decode_batch,
    head_key,
    gather_logits,
    kernel_details,
    operator_work=False,
    default,
    position_shards,
    dtype,
    attn,
    cp,
    block,
    ring_overlap,
    tiled,
    tensor,
    _speculation,
    topology,
    moe,
    overrides,
    kv_group_size,
    shard_dense,
    auto,
    cp_algorithm,
    device,
    resources,
    pooled,
    factors,
):
    """Bind immutable deployment choices and local caches to the phase runner."""
    states, storage, used, audit, layer_usage = (
        ledger.states,
        ledger.storage,
        ledger.used,
        ledger.audit,
        ledger.layer_usage,
    )
    profile = resources.profile
    base = resources.compute()
    cp_stride = topology.strides(p)[1] if topology else 1
    cost_for = lru_cache(maxsize=None)(quantized_linear)
    compute_hw = lru_cache(maxsize=None)(resources.compute)

    @lru_cache(maxsize=128)
    def price_experts(m, tokens, gate, down, step, policy_sm, phase, layer,owners):
        from .integrated import rank_price
        return grouped_cost(
            m,
            p,
            tokens,
            moe,
            device,
            dtype,
            dict(gate_up=gate, down=down),
            profile,
            factors,
            topology,
            detailed,
            fused_swiglu,
            step,
            policy_sm,
            network=integration.network if integration else None,
            buffering=integration.buffering if integration else None,
            routing=integration.routing if integration else None, layer=layer, phase=phase,owners=owners,
            rank_cost=(lambda ops: rank_price(ops, resources, integration, phase, policy_sm)) if integration else None,
        )

    cost_latent = lru_cache(maxsize=512)(latent_cost)
    cost_attention = lru_cache(maxsize=512)(attention_cost)
    cost_shards = lru_cache(maxsize=512)(sharded_ops)
    cost_context = lru_cache(maxsize=512)(context_ops)

    def phase(
        seq,
        decode,
        segment=None,
        lanes=None,
        sources=None,
        step=0,
        ep_stages=None,
        source=0,
        program=None,
        algorithm="ring" if auto else cp_algorithm,
    ):
        retain = program is not None
        if integration and program is None:
            from .cuda import Program
            program=Program()
        if integration:
            program.capture_hidden=True
        handoff = algorithm == "handoff"
        layer_usage.clear()
        m = model
        degree = p.prefill_ranks if handoff or shard_dense else 1
        times = Counter()
        work = Counter()
        history = segment.history if segment else 0
        background = segment.decode_batch if segment else 0
        past = segment.decode_history if segment else 0
        local_seq = seq if decode else ceil(seq / degree)
        t = (p.batch if decode else p.batch * local_seq) + background
        if lanes:
            t = sum(ceil(x.query / degree) for x in lanes)
        matrix_names = set()
        selected = []
        decoding = all(x.decode for x in lanes) if lanes else decode
        phase_sm = (
            sm
            if sm and sm.preempt_phase in ("all", "decode" if decoding else "prefill")
            else quiet
        )
        policy_sm = phase_sm if sm and sm.preempt_layer is None else quiet

        def add(
            op,
            count=1,
            hardware=None,
            input_bytes=None,
            operand_bytes=2,
            custom=None,
            info=None,
            exposed=1.0,
            precision=None,
        ):
            if op.tree and integration and integration.access and all(n == 1 for n in op.tree):
                op = replace(op, tree=())
            if op.tree and op.name in ("attention", "mla_prefill"):
                from ..operators.tree import sparse_work

                tile = _speculation.get("tree_tile", (1, 1))
                op, useful, issued = sparse_work(op, m, p, tile)
                work["tree_pairs"] += count * useful
                work["tree_padded_pairs"] += count * issued
                work["tree_tile_utilization"] = (
                    work["tree_pairs"] / work["tree_padded_pairs"]
                )
                custom = info = None
            hw = hardware or (tensor if op.matrix else base)
            wop = op.work
            work["flops"] += wop.flops * count
            if op.name == "tree_attention":
                work["tree_attention_flops"] += count * wop.flops
                work["tree_attention_bytes"] += count * wop.hbm_bytes
            cost = wop.on(hw)
            us = cost.us
            traffic = wop.hbm_bytes
            grid = estimate = None
            compute_us, memory_us = cost.compute_s * 1e6, cost.memory_s * 1e6
            if (
                (profile or tiled or moe or cp)
                and not wop.link_bytes
                and (wop.flops or wop.hbm_bytes or wop.auxiliary_ops or wop.special)
            ):
                estimate = custom or kernel_cost(
                    wop,
                    hw,
                    profile,
                    factors,
                    op.shape if profile and op.matrix else (),
                    input_bytes,
                    operand_bytes,
                    policy_sm,
                    op.name,
                    integration.buffering if integration else None,
                )
                if sm and info and info.get("ctas"):
                    estimate = attention_grid(
                        op.name, estimate, info, profile, policy_sm, hw.hbm
                    )
                grid = estimate.get("cta")
                if grid:
                    work["cta_blocks"] += count * grid["blocks"]
                    work["cta_waves"] += count * grid["waves"]
                    work["sm_preemptions"] += count * grid["preemptions"]
                    work["sm_delay_ms"] += count * grid["delay_us"] / 1000
                    work["checkpoint_traffic"] += count * grid.get(
                        "checkpoint_traffic", 0
                    )
                    work["modeled_hbm_bytes"] += count * grid.get(
                        "checkpoint_traffic", 0
                    )
                    work["checkpoint_bytes"] = max(
                        work["checkpoint_bytes"], grid["checkpoint_bytes"]
                    )
                us = estimate["us"]
                traffic = estimate["hbm_bytes"] + (
                    grid.get("checkpoint_traffic", 0) if grid else 0
                )
                resources = estimate["resource_us"]
                compute_us = max(resources[k] for k in ("tensor", "scalar", "sfu"))
                memory_us = max(
                    resources.get(k, 0) for k in ("l2", "smem", "hbm", "gather")
                )
                if operator_work:
                    work[op.name + ".traffic_bytes"] += count * traffic
                    work[op.name + ".tensor_ms"] += count * resources["tensor"] / 1000
                    work[op.name + ".bound_" + estimate["dominant"] + "_ms"] += count * us / 1000
                work["ideal_local_ms"] += count * cost.us / 1000
                work["bound_" + estimate["dominant"] + "_ms"] += count * us / 1000
                for level in ("hbm", "l2", "smem"):
                    work["modeled_" + level + "_bytes"] += (
                        count * estimate[level + "_bytes"]
                    )
                if op.matrix and profile:
                    work["gemm_padded_flops"] += count * estimate["padded_flops"]
                if kernel_details:
                    selected.append(
                        dict(
                            op=op.name,
                            shape=op.shape,
                            count=count,
                            logical_flops=wop.flops,
                            logical_hbm_bytes=wop.hbm_bytes,
                            ideal_us=cost.us,
                            **deepcopy(estimate),
                        )
                    )
                    if info:
                        selected[-1]["attention"] = dict(info)
            if op.background:
                work["background_core_ms"] += count * us / 1000
            prior_history = work["history_read_bytes"]
            if info and "history_read_bytes" in info:
                work["history_read_bytes"] += count * info["history_read_bytes"]
            elif op.name in ("attention", "mla_decode", "latent_read", "index_score"):
                length = past if op.background else (seq - 1 if decode else history)
                batch = background if op.background else p.batch
                if op.span:
                    batch, size, decoding, offset = op.span
                    length = size - 1 if decoding else offset
                if op.name == "attention":
                    limit = min(length, m.window - 1) if m.window else length
                    dim = m.dim
                    vectors = 2 * kv_heads(m, p)
                else:
                    limit = (
                        min(length, m.index_top or length)
                        if op.name == "mla_decode"
                        else length
                    )
                    if m.window:
                        limit = min(length, m.window - 1)
                        if op.name == "mla_decode" and m.index_top:
                            limit = min(limit, m.index_top - 1)
                    dim = m.index_dim if op.name == "index_score" else m.latent + m.rope
                    vectors = 1
                size = dim * WIDTH[kv_dtype] + (
                    2 * ceil(dim / kv_group_size) if kv_group_size else 0
                )
                work["history_read_bytes"] += count * batch * limit * vectors * size
            if wop.auxiliary_ops:
                work["auxiliary_ops"] += count * wop.auxiliary_ops
                work[op.name + ".auxiliary_ops"] += count * wop.auxiliary_ops
                aux_ms = count * wop.auxiliary_ops * 1000 / (hw.conversion or hw.scalar)
                work["auxiliary_ms"] += aux_ms
                work[op.name + ".auxiliary_ms"] += aux_ms
            for kind, amount in wop.special:
                work[op.name + "." + kind] += count * amount
            if wop.state_bytes:
                work[op.name + ".state_bytes"] += count * wop.state_bytes
            work["hbm_bytes"] += wop.hbm_bytes * count
            if not wop.link_bytes:
                work["compute_ms"] += count * compute_us / 1000
                work["memory_ms"] += count * memory_us / 1000
                work["local_ms"] += count * us / 1000
                work[op.name + ".flops"] += count * wop.flops
                work[op.name + ".hbm_bytes"] += count * wop.hbm_bytes
            if topology and wop.link_bytes:
                local, remote = topology.traffic(p, op.name, wop.link_bytes, count)
                work["intra_bytes"] += local
                work["inter_bytes"] += remote
                if program and count:
                    duration = (
                        exposed
                        * 1000
                        * (local / hw.link + remote / topology.network_rate(p))
                        / count
                    )
                    program.add(
                        op.name,
                        duration,
                        traffic,
                        local / count,
                        remote / count,
                        op.shape,
                    )
                times[op.name + ".intra"] += exposed * 1000 * local / hw.link
                times[op.name + ".inter"] += (
                    exposed * 1000 * remote / topology.network_rate(p)
                )
            else:
                work["link_bytes"] += count * wop.link_bytes
                if program and count:
                    program.add(
                        op.name,
                        exposed * us / 1000,
                        traffic,
                        wop.link_bytes,
                        shape=op.shape,
                        cta=grid,
                    )
                if integration and program and count and exposed*us>0 and not wop.link_bytes:
                    from .integrated import record
                    subwork = addresses = None
                    if integration.operators or integration.access:
                        span = op.span or ((background, past+1, True, 0) if op.background
                                          else (p.batch, seq, decode, history))
                    if integration.operators:
                        from ifsim.operators.substeps import describe
                        subwork = describe(op, m, p, chunk, span, info, integration.operators.hybrid)
                    if integration.access:
                        from ifsim.operators.access import descriptor
                        addresses = descriptor(op, m, p, span, info, block, attn, integration.access)
                    owners=()
                    if program.cache and op.span and lanes:
                        b,seq_len,is_decode,base_pos=op.span
                        refs=tuple(l.id for l in lanes if l.decode==is_decode and
                            (l.history+1==seq_len if is_decode else l.history==base_pos and l.query==seq_len)
                            and (not op.tree or l.tree==op.tree))
                        if len(refs)==b:
                            owners=refs
                    record(program,op,estimate,compute_us,memory_us,operand_bytes,input_bytes,precision,
                           (work["history_read_bytes"] - prior_history) / count,
                           (wop, hw, policy_sm, (estimate or {}).get("group_rows")) if op.matrix else None,
                           subwork, addresses, owners)
                times[op.name] += exposed * count * us / 1000

        def run_attention(op, count):
            if op.span:
                b, n, decoding, offset = op.span
            elif op.background:
                b, n, decoding, offset = background, past + 1, True, 0
            else:
                b, n, decoding, offset = p.batch, seq, decode, history
            if cp and (not decoding or p.kv_ranks > 1):
                inputs = (
                    m,
                    p,
                    b,
                    1 if decoding else n,
                    n - 1 if decoding else offset,
                    decoding,
                )
                if m.latent or m.window:
                    table = cost_shards(
                        *inputs,
                        attn,
                        block,
                        WIDTH[kv_dtype],
                        kv_group_size,
                        base,
                        profile,
                        factors,
                    )
                    operations = table.get(op.name, ())
                else:
                    operations = cost_context(
                        *inputs,
                        kv_width(m, kv_dtype, kv_group_size),
                        kv_group_size,
                        attn,
                        block,
                        base,
                        profile,
                        factors,
                        algorithm,
                    )
                for name, kernel, stats, estimate in operations:
                    exposed = 1.0
                    if name == "cp_ring_kv":
                        _, _, detail, cost = next(
                            x for x in operations if x[0] == "attention"
                        )
                        rate = (
                            topology.network_rate(p)
                            if topology
                            and cp_stride * p.prefill_ranks > topology.per_node
                            else base.link
                        )
                        raw = 1000 * kernel.link_bytes / rate
                        hidden = hidden_ms(
                            detail["layout"]["step_pairs"],
                            cost["us"] / 1000,
                            raw,
                            ring_overlap,
                        )
                        exposed = (raw - hidden) / raw
                        work["ring_raw_ms"] += count * raw
                        work["ring_hidden_ms"] += count * hidden
                        work["ring_exposed_ms"] += count * (raw - hidden)
                    if stats:
                        if stats.get("splits", 1) > 1:
                            work["attention_local_partials"] += count * stats["splits"]
                        if "layout" in stats:
                            work["cp_pair_imbalance_max"] = max(
                                work["cp_pair_imbalance_max"],
                                stats["layout"]["imbalance"],
                            )
                        for field in (
                            "pairs",
                            "padded_pairs",
                            "kv_tiles",
                            "scalar_ops",
                            "online_updates",
                            "page_lookups",
                            "page_bytes",
                            "kv_load_bytes",
                            "ring_steps",
                            "index_candidates",
                            "index_selected",
                            "fusion_saved_rows",
                            "fusion_ops",
                            "kv_loaded_rows",
                            "sort_items",
                            "sort_ops",
                            "sort_bytes",
                            "gather_segments",
                            "gather_latency_us",
                            "gather_hbm_extra",
                            "gather_l2_extra",
                            "gather_metadata_bytes",
                            "fusion_mask_ops",
                            "union_bytes",
                            "fusion_smem_bytes",
                            "fusion_barriers",
                            "fusion_stall_us",
                        ):
                            work["attention_" + field] += count * stats.get(field, 0)
                        work["kv_scale_bytes"] += count * stats.get("kv_scale_bytes", 0)
                        work["attention_workspace_bytes"] = max(
                            work["attention_workspace_bytes"],
                            stats.get("workspace_bytes", 0),
                        )
                    if kernel.link_bytes:
                        work[name + "_bytes"] += count * kernel.link_bytes
                    shape = op.shape
                    if (
                        decoding
                        and stats
                        and attn.backend == "split_kv"
                        and "splits" in stats
                    ):
                        shape = (stats["splits"],)
                    add(
                        replace(op, name=name, shape=shape, work=kernel),
                        count,
                        custom=estimate,
                        info=stats,
                        exposed=exposed,
                    )
                    if integration and name == 'cp_ring_kv' and count:
                        program.rings[id(program.blocks[program.key][-1])] = (
                            detail['layout']['step_pairs'], raw, ring_overlap)
                return
            if op.tree and integration and integration.access and all(n == 1 for n in op.tree):
                op = replace(op, tree=())
            if op.tree and not m.latent:
                add(op, count)
                return
            if m.latent:
                kernels = cost_latent(
                    m,
                    b,
                    1 if decoding else n,
                    n - 1 if decoding else offset,
                    m.heads // p.tp,
                    base,
                    config=attn,
                    decode=decoding,
                    block=block,
                    kv_width=WIDTH[kv_dtype],
                    kv_group_size=kv_group_size,
                    profile=profile,
                    scenario=factors,
                )
                names = [op.name]
                if op.name == "index_topk" and "index_sort" in kernels:
                    names.append("index_sort")
                if op.name == "mla_prefill" and "dsa_union" in kernels:
                    names.insert(0, "dsa_union")
                if op.name == "mla_decode" and "split_kv_reduce" in kernels:
                    names.append("split_kv_reduce")
                for name in names:
                    kernel, estimate, stats = kernels[name]
                    for metric in (
                        "pairs",
                        "padded_pairs",
                        "kv_tiles",
                        "online_updates",
                        "scalar_ops",
                        "page_lookups",
                        "page_bytes",
                        "kv_load_bytes",
                        "index_candidates",
                        "fusion_saved_rows",
                        "fusion_ops",
                        "kv_loaded_rows",
                        "sort_items",
                        "sort_ops",
                        "sort_bytes",
                        "gather_segments",
                        "gather_latency_us",
                        "gather_hbm_extra",
                        "gather_l2_extra",
                        "gather_metadata_bytes",
                        "fusion_mask_ops",
                        "union_bytes",
                        "fusion_smem_bytes",
                        "fusion_barriers",
                        "fusion_stall_us",
                        "index_selected",
                        "index_score_bytes",
                        "index_comparisons",
                        "index_id_bytes",
                    ):
                        if metric in stats:
                            work["attention_" + metric] += count * stats[metric]
                    work["kv_scale_bytes"] += count * stats.get("kv_scale_bytes", 0)
                    work["attention_workspace_bytes"] = max(
                        work["attention_workspace_bytes"],
                        stats.get("workspace_bytes", 0),
                    )
                    add(
                        replace(op, name=name, work=kernel),
                        count,
                        custom=estimate,
                        info=stats,
                    )
                return
            result = cost_attention(
                b,
                1 if decoding else n,
                n - 1 if decoding else offset,
                m.heads // p.tp,
                kv_heads(m, p),
                m.dim,
                base,
                config=attn,
                decode=decoding,
                block=block,
                window=m.window,
                kv_width=WIDTH[kv_dtype],
                kv_group_size=kv_group_size,
                profile=profile,
                scenario=factors,
            )
            stats = result.stats
            for name in (
                "pairs",
                "padded_pairs",
                "kv_tiles",
                "online_updates",
                "scalar_ops",
                "page_lookups",
                "page_bytes",
                "kv_load_bytes",
            ):
                work["attention_" + name] += count * stats[name]
            work["kv_scale_bytes"] += count * stats["kv_scale_bytes"]
            work["attention_workspace_bytes"] = max(
                work["attention_workspace_bytes"], stats["workspace_bytes"]
            )
            add(
                replace(op, work=result.core), count, custom=result.estimate, info=stats
            )
            if stats["workspace_bytes"]:
                add(
                    replace(op, name="split_kv_reduce", work=result.reduction),
                    count,
                    custom=result.reduce_estimate,
                )

        def run_experts(index, count, resident):
            policies = {}
            for name in ("gate_up", "down"):
                q = default
                for alias in (name, "expert_" + name):
                    for candidate in [alias, f"{index}.{alias}"] if index else [alias]:
                        if candidate in overrides:
                            used.add(candidate)
                            q = overrides[candidate]
                policies[name] = q
            stages, weights, scratch, workspace = price_experts(
                m,
                sources or t,
                policies["gate_up"],
                policies["down"],
                step if moe.hot_schedule or moe.hot_stride or integration and integration.routing else 0,
                policy_sm,
                "decode" if decoding else "mixed" if background or (lanes and any(x.decode for x in lanes)) else "prefill",
                int(index or 0) if integration and integration.routing else 0,
                getattr(program,"owners",()),
            )
            if sources is not None:
                workspace = stages[0][0]["rank_workspace"][source]
                scratch = max(stage["rank_scratch"][source] for stage, _ in stages)
            if ep_stages is not None:
                ep_stages.extend(dict(stage, layers=count) for stage, _ in stages)
            if custom and not lanes:
                entry = audit[int(index)]
                entry["expert_workspace_bytes"] = max(
                    entry.get("expert_workspace_bytes", 0), workspace
                )
                if not decode:
                    entry.setdefault("expert_chunks", []).append(
                        {
                            "assignments": t * p.ep * m.top,
                            "rank_rows": [
                                sum(stage["rank_rows"][i] for stage, _ in stages)
                                for i in range(p.ep)
                            ],
                            "workspace_bytes": workspace,
                            "exposed_ms": sum(
                                stage["exposed_dispatch_us"]
                                + stage["exposed_combine_us"]
                                for stage, _ in stages
                            )
                            / 1000,
                        }
                    )
            local = m.experts // p.ep
            if integration and integration.routing:
                copies = Counter(dst for _, dst in integration.routing.replicas)
                local += max(copies.values(), default=0)
                for detail, _ in stages:
                    if "routing" in detail:
                        route = detail["routing"]
                        program.routes.append(route)
                        for k in ("accepted", "dropped", "rerouted"):
                            work["moe_" + k] += route[k]*count
            resident["parameters"] += local * 3 * m.hidden * (m.expert_dim // p.tp)
            fields = ("payload", "scales", "zeros")
            for parts in weights.values():
                for field, size in zip(fields, parts):
                    resident[field] += local * size
            work["moe_workspace_bytes"] = max(work["moe_workspace_bytes"], workspace)
            work["moe_assignments"] += (
                (sum(sources) if sources else t * p.ep) * m.top * count
            )
            work["moe_resident_weight_bytes"] += (
                local * sum(map(sum, weights.values())) * count
            )
            for chunk_index, (stage, ops) in enumerate(stages):
                sent = max(map(sum, stage["flow"])) if "routing" in stage else stage["tokens"] * m.top
                rank = stage["critical_rank"]
                work["moe_max_imbalance"] = max(
                    work["moe_max_imbalance"], stage["imbalance"]
                )
                work["moe_max_expert_imbalance"] = max(
                    work["moe_max_expert_imbalance"], stage["expert_imbalance"]
                )
                work["moe_peak_expert_rows"] = max(
                    work["moe_peak_expert_rows"], max(map(max, stage["rows"]))
                )
                work["moe_remote_assignments"] += count * (
                    sum(stage["rank_rows"])
                    - sum(row[i] for i, row in enumerate(stage["flow"]))
                )
                work["moe_critical_rows"] += count * stage["rank_rows"][rank]
                work["moe_active_expert_calls"] += count * stage["active"][rank]
                work["moe_weight_bytes"] += count * stage["rank_weight_bytes"][rank]
                work["moe_group_weight_bytes"] += count * sum(
                    stage["rank_weight_bytes"]
                )
                work["moe_expert_ms"] += count * stage["compute_us"] / 1000
                if p.ep > 1:
                    add(
                        Op(
                            "dispatch_pack",
                            Work(sent, sent * (4 * m.hidden + 16), scalar=True),
                        ),
                        count,
                    )
                for name, size in (
                    ("dispatch", 2 * m.hidden + 8),
                    ("combine", 2 * m.hidden),
                ):
                    raw = count * stage[name + "_us"] / 1000
                    exposed = count * stage["exposed_" + name + "_us"] / 1000
                    if integration and integration.network and p.ep>1:
                        work["moe_wire_bytes"] += count * stage[name+"_wire_bytes"]
                        work["moe_flows"] += count * stage[name+"_flows"]
                        work["moe_rounds"] += count * bool(stage[name+"_flows"])
                    work["moe_" + name + "_ms"] += raw
                    work["moe_hidden_ms"] += raw - exposed
                    work["moe_exposed_ms"] += exposed
                    intra = count * stage["intra_rows"] * size
                    inter = count * stage["inter_rows"] * size
                    work["moe_" + name + "_bytes"] += intra + inter
                    work["moe_" + name + "_intra_bytes"] += intra
                    work["moe_" + name + "_inter_bytes"] += inter
                    if topology:
                        work["intra_bytes"] += intra
                        work["inter_bytes"] += inter
                    else:
                        work["link_bytes"] += intra
                    times[name] += exposed
                    if program:
                        if name == "dispatch":
                            program.add(
                                name, exposed / count, 0, intra / count, inter / count,
                                exchange=(chunk_index, stage, size) if p.ep > 1 else None,
                            )
                        else:
                            combine = (
                                name,
                                exposed / count,
                                0,
                                intra / count,
                                inter / count,
                            )
                for op, hw, price in ops:
                    if op.matrix:
                        matrix_names.add(op.name)
                        name = op.name.removeprefix("expert_")
                        rows, k, n, _, active = op.shape
                        for field, size in zip(fields, weights[name]):
                            work["matrix_" + field + "_bytes"] += count * active * size
                            work[op.name + "." + field + "_bytes"] += (
                                count * active * size
                            )
                            work["matrix_bytes"] += count * active * size
                        q = policies[name]
                        if q and q.mode != "bandwidth":
                            if q.native:
                                data, scale = q.activation_storage(rows, k)
                                work["activation_scale_bytes"] += count * scale
                                if q.mode == "separate":
                                    work["activation_roundtrip_bytes"] += (
                                        2 * count * (data + scale)
                                    )
                            elif q.mode == "separate" and q.weight not in (
                                "bf16",
                                "fp16",
                            ):
                                work["weight_roundtrip_bytes"] += (
                                    4 * k * n * active * count
                                )
                        for level in ("hbm", "l2"):
                            work["moe_operand_b_" + level + "_bytes"] += (
                                count * price["operand_b_" + level + "_bytes"]
                            )
                        work["moe_logical_flops"] += op.work.flops * count
                        work["moe_padded_flops"] += (
                            price.get("padded_flops", op.work.flops) * count
                        )
                    add(op, count, hw, price.get("input_bytes"), price.get("operand_bytes", 2), custom=price,
                        precision=policies.get(op.name.removeprefix("expert_")))
                    if kernel_details and op.name == "expert_gate_up":
                        selected[-1]["moe"] = stage
                if program:
                    program.add(*combine, exchange=(chunk_index, stage, 2 * m.hidden) if p.ep > 1 else None)
                if p.ep > 1:
                    add(
                        Op(
                            "combine_unpack",
                            Work(sent, sent * (4 * m.hidden + 4), scalar=True),
                        ),
                        count,
                    )
            return scratch

        def run_chain(op, count):
            # Token-wise GEMMs run on each shard. Conv and delta dependencies
            # serialize the active intervals and preserve one final state per rank.
            b, rows, _, offset = op.span or (p.batch, seq, False, history)
            ranks = min(rows, degree)
            g, h = m.key_heads // p.tp, m.value_heads // p.tp
            k, v = m.key_dim, m.value_dim
            for i in range(ranks):
                length = rows // ranks + int(i < rows % ranks)
                initial = bool(i or offset)
                if op.name == "conv1d":
                    part = causal_conv1d(b, length, 2 * g * k + h * v, m.conv_kernel)
                    if initial:
                        part = replace(
                            part, hbm_bytes=part.hbm_bytes + part.state_bytes
                        )
                else:
                    part = chunk_gated_delta_rule(
                        b, length, h, k, v, chunk, key_heads=g, initial=initial
                    )
                add(
                    replace(
                        op,
                        work=replace(
                            part, state_bytes=part.state_bytes if i == 0 else 0
                        ),
                        span=(b, length, False, int(initial)),
                    ),
                    count,
                )
                if i:
                    work["state_read_bytes"] += count * part.state_bytes
                if i + 1 < ranks:
                    add(Op("gdn_handoff", Work(link_bytes=part.state_bytes)), count)
                    work["gdn_handoff_bytes"] += count * part.state_bytes
            hops = ceil(log2(degree))
            add(Op("gdn_broadcast", Work(link_bytes=hops * part.state_bytes)), count)
            work["gdn_broadcast_bytes"] += count * hops * part.state_bytes

        def run(key, ops, count, *, engram_bytes=0):
            kind, index = key
            shape = custom[int(index)][0] if custom and index else m
            resident = Counter()
            scratch = 0
            skip_routed = False
            for op in ops:
                if moe and op.name == "dispatch":
                    scratch = max(scratch, run_experts(index, count, resident))
                    skip_routed = True
                    continue
                if skip_routed:
                    skip_routed = op.name != "combine"
                    continue
                if moe and op.name == "weighted_sum":
                    # Local BF16 routing scores, one multiply per expert and K-1 adds.
                    op = replace(
                        op,
                        work=Work(
                            t * m.hidden * (2 * m.top - 1),
                            2 * t * ((m.top + 1) * m.hidden + m.top),
                            scalar=True,
                        ),
                    )
                if moe and op.name == "weighted_sum" and integration and integration.routing:
                    selected_routes = [r for r in program.routes if r["layer"] == int(index or 0)]
                    if selected_routes:
                        accepted = sum(sum(r["flow"][source]) for r in selected_routes)
                        active = sum(r["nonempty"][source] for r in selected_routes)
                        op = replace(op, work=Work(m.hidden * (2*accepted-active),
                                                   2*((accepted+t)*m.hidden+accepted), scalar=True))
                if (
                    handoff
                    and op.name in ("conv1d", "delta_chunk")
                    and not (op.span[2] if op.span else decode or op.background)
                ):
                    if op.weights:
                        resident["parameters"] += op.weights
                        resident["payload"] += op.weights * w
                    run_chain(op, count)
                    continue
                context_kernel = cp and (
                    p.kv_ranks > 1
                    or not (op.span[2] if op.span else decode or op.background)
                )
                if position_shards and op.name == "latent_read":
                    run_attention(op, count)
                    continue
                if (tiled or context_kernel) and op.name in (
                    "attention",
                    "mla_decode",
                    "mla_prefill",
                    "index_score",
                    "index_topk",
                ):
                    run_attention(op, count)
                    continue
                if not op.background:
                    resident["parameters"] += op.weights
                if op.matrix:
                    matrix_names.add(op.name)
                q = default
                if op.matrix:
                    base_name = "kv_up" if op.name in ("absorb_q", "expand_v") else op.name
                    for name in [base_name, f"{index}.{base_name}"] if index else [base_name]:
                        if name in overrides:
                            used.add(name)
                            q = overrides[name]
                if model.o_groups and op.name in ("out_group", "index_key", "index_weight", "compress_kv", "compress_gate"):
                    q = None
                if model.o_groups and op.name == "engram":
                    resident["payload"] += engram_bytes
                    add(op, count, compute_hw("fp8"))
                    continue
                if not op.matrix or q is None:
                    if not op.background:
                        resident["payload"] += op.weights * w
                    if op.matrix:
                        _, k, n, _, active = op.shape
                        work["matrix_bytes"] += k * n * active * w * count
                    if kv_group_size and kind != "linear_attention":
                        before = op.work.hbm_bytes
                        if op.span:
                            b, n, decoding, offset = op.span
                            op = cache_conversion(
                                op,
                                shape,
                                replace(p, batch=b),
                                n,
                                decoding,
                                kv_group_size,
                                offset,
                            )
                        elif op.background:
                            op = cache_conversion(
                                op,
                                m,
                                replace(p, batch=background),
                                past + 1,
                                True,
                                kv_group_size,
                            )
                        else:
                            op = cache_conversion(
                                op, shape, p, seq, decode, kv_group_size, history
                            )
                        work["kv_scale_bytes"] += count * (op.work.hbm_bytes - before)
                    add(op, count, operand_bytes=1 if dtype == "fp8" else 2)
                    continue
                rows, k, n, copies, active = op.shape
                cost = cost_for(rows, k, n, q, active)
                if q.native and q.mode != "bandwidth":
                    a_data, a_scale = q.activation_storage(rows, k)
                    work["activation_scale_bytes"] += a_scale * count
                    if q.mode == "separate":
                        work["activation_roundtrip_bytes"] += (
                            2 * (a_data + a_scale) * count
                        )
                elif cost.scratch:
                    work["weight_roundtrip_bytes"] += 4 * k * n * active * count
                for field_name in ("payload", "scales", "zeros"):
                    size = getattr(cost, field_name)
                    if not op.background:
                        resident[field_name] += size * copies
                    work["matrix_" + field_name + "_bytes"] += size * active * count
                    work["matrix_bytes"] += size * active * count
                    work[op.name + "." + field_name + "_bytes"] += size * active * count
                if cost.conversion.hbm_bytes:
                    suffix = ".quantize" if q.native else ".dequantize"
                    add(Op(op.name + suffix, cost.conversion), count)
                scratch = max(scratch, cost.scratch)
                packed_input = q.native and q.mode == "separate"
                add(
                    replace(op, work=cost.gemm),
                    count,
                    compute_hw(cost.compute),
                    cost.scratch if packed_input else None,
                    WIDTH[q.activation] if q.native else 2,
                    precision=q,
                )
            if custom and lanes:
                layer_usage[key] = (
                    scratch,
                    work["attention_workspace_bytes"],
                    work["moe_workspace_bytes"],
                )
            if lanes:
                work["conversion_scratch"] = max(work["conversion_scratch"], scratch)
                return
            if custom and pooled:
                layer_usage[key] = (
                    scratch,
                    work["attention_workspace_bytes"],
                    work["moe_workspace_bytes"],
                )
            if key not in storage:
                resident["scratch"] = scratch
                storage[key] = resident
            elif not decode or shape.latent or background or moe:
                # MLA partitions kv_up differently in its two phases.
                for field_name in ("payload", "scales", "zeros"):
                    storage[key][field_name] = max(
                        storage[key][field_name], resident[field_name]
                    )
                storage[key]["scratch"] = max(storage[key]["scratch"], scratch)

        # DeepSeek-V4.1 keeps the vocabulary embedding replicated.  It does
        # not participate in TP, so there is no embedding all-reduce.
        embedding_tp = 1 if getattr(model, "engram_layer_ids", ()) else p.tp
        for op in vocab_parallel_embedding(
            t, m.hidden, m.vocab, embedding_tp, w, detailed=detailed
        ):
            add(op)
        if detailed:
            add(Op("input_norm", rmsnorm(t, m.hidden)))
        if model.o_groups:
            from ifsim.operators.v41 import block_ops
            if cp or p.pp != 1 or model.o_groups % p.tp or model.index_heads % p.tp or not model.window:
                raise ValueError("V4.1 requires TP-divisible groups/heads, a window and PP=CP=1")
            if lanes:
                packed = Counter((x.history,x.query,x.decode) for x in lanes)
                spans = [(b,*shape) for shape,b in packed.items()]
            else:
                spans = [(p.batch, seq-1 if decode else history, 1 if decode else seq, decode)]
                if background:
                    spans.append((background,past,1,True))
        for key, count in groups.items():
            policy_sm = (
                phase_sm
                if sm and (sm.preempt_layer is None or key[1] == str(sm.preempt_layer))
                else quiet
            )
            if program:
                program.key = key
            if model.o_groups:
                i = int(key[1])
                ops = []
                engram_bytes = 0
                if i in model.engram_layer_ids:
                    e = engram_cost(model,t,1,resources,layer_id=i,
                                    phase="decode" if decoding else "prefill")
                    engram_bytes = int(e["weight_bytes"])
                    work["engram_host_bytes"] += e["lookup_bytes"]
                    ops.append(Op("engram_prefetch", Work(hbm_bytes=e["prefetch_us"]*base.hbm/1e6)))
                    ops.append(Op("engram", e["work"]))
                    ops.append(Op("engram_gate", Work(10*t*m.hidden*m.engram_hc_mult,
                                  2*t*m.hidden*(3*m.engram_hc_mult+1), scalar=True)))
                ops.extend(block_ops(m,p,i,spans,w,WIDTH[kv_dtype],attn,routing,detailed,
                                     fused_swiglu,factors.l2_reuse if factors else 1,work,count))
                run(key, ops, count, engram_bytes=engram_bytes)
                continue
            if lanes:
                m = custom[int(key[1])][0] if custom else model
                if custom:
                    old_attention = work.pop("attention_workspace_bytes", 0)
                    old_experts = work.pop("moe_workspace_bytes", 0)
                ops = list(
                    packed_layer(
                        m,
                        p,
                        key[0],
                        lanes,
                        w,
                        WIDTH[kv_dtype],
                        routing,
                        chunk=chunk,
                        detailed=detailed,
                        fused=fused_swiglu,
                        local_tokens=t,
                    )
                )
                work["state_read_bytes"] += count * sum(
                    op.work.state_bytes
                    for op in ops
                    if op.span and (op.span[2] or op.span[3])
                )
                if key[1] and int(key[1]) in getattr(model, "engram_layer_ids", ()):
                    e = engram_cost(model, t, 1, resources, layer_id=int(key[1]),
                                    phase="decode" if decode else "prefill")
                    prefetch_work = Work(hbm_bytes=e["prefetch_us"] / 1e6 * base.hbm)
                    ops.extend((
                        Op("engram_prefetch", prefetch_work),
                        Op("engram", e["work"]),
                    ))
                run(key, ordered(ops) if program else ops, count)
                if custom:
                    work["attention_workspace_bytes"] = max(
                        old_attention, work["attention_workspace_bytes"]
                    )
                    work["moe_workspace_bytes"] = max(
                        old_experts, work["moe_workspace_bytes"]
                    )
                continue
            shape = custom[int(key[1])][0] if custom else model
            m = shape
            ops = list(
                layer(
                    shape,
                    p,
                    key[0],
                    local_seq,
                    decode,
                    w,
                    WIDTH[kv_dtype],
                    routing,
                    chunk=chunk,
                    detailed=detailed,
                    fused=fused_swiglu,
                    history=history,
                    background=background,
                    past=past,
                )
            )
            if not decode:
                states[key[0]] = max(
                    states.get(key[0], 0), sum(op.work.state_bytes for op in ops)
                )
            if not decode and key[0] == "linear_attention":
                work["state_read_bytes"] += count * sum(
                    op.work.state_bytes for op in ops if op.background or history
                )
            if custom and not decode:
                entry = audit[int(key[1])]
                weights = Counter()
                for op in ops:
                    if not op.background:
                        weights[op.name] += op.weights
                entry.update(
                    weights=dict(weights),
                    state_bytes=max(
                        entry.get("state_bytes", 0),
                        sum(op.work.state_bytes for op in ops),
                    ),
                )
                if decode_batch:
                    entry.setdefault("mixed_chunks", []).append(
                        dict(
                            foreground_rows=p.batch * local_seq,
                            background_rows=background,
                            background_history=past if background else None,
                        )
                    )
                before = times.copy()
            if custom:
                old_attention = work.pop("attention_workspace_bytes", 0)
                old_experts = work.pop("moe_workspace_bytes", 0)
            if key[1] and int(key[1]) in getattr(model, "engram_layer_ids", ()):
                e = engram_cost(model, t, 1, resources, layer_id=int(key[1]),
                                phase="decode" if decode else "prefill")
                prefetch_work = Work(hbm_bytes=e["prefetch_us"] / 1e6 * base.hbm)
                ops.extend((
                    Op("engram_prefetch", prefetch_work),
                    Op("engram", e["work"]),
                ))
            run(key, ops, count)
            if custom:
                item = audit[int(key[1])]
                item["attention_workspace_bytes"] = max(
                    item.get("attention_workspace_bytes", 0),
                    work["attention_workspace_bytes"],
                )
                work["attention_workspace_bytes"] = max(
                    old_attention, work["attention_workspace_bytes"]
                )
                work["moe_workspace_bytes"] = max(
                    old_experts, work["moe_workspace_bytes"]
                )
            if custom and not decode:
                entry["prefill"] = dict(Counter(entry["prefill"]) + (times - before))
        m = model
        policy_sm = phase_sm if sm and sm.preempt_layer is None else quiet
        if program:
            program.key = "pipeline"
        add(Op("pipeline", p2p(2 * t * m.hidden)), p.pp - 1)
        rows = p.batch + background if decode else segment.logits_rows
        if rows:
            if program:
                program.key = "head"
            run(
                head_key,
                lm_head(rows, m.hidden, m.vocab, p.tp, w, gather=gather_logits),
                1,
            )
        if integration:
            from .integrated import lower
            lower(program,graph,p,resources,integration,times,work,topology=topology,grouped=bool(moe),retain=retain,
                  phase="decode" if decoding else "mixed" if background or (lanes and any(x.decode for x in lanes)) else "prefill")
        work["linear_ms"] = sum(times[name] for name in matrix_names) + times.get("gdn_projections", 0)
        return times, work, selected

    return phase
