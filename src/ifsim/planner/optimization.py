"""Deployment axes, feasibility filters and objective ordering."""

from dataclasses import replace
from itertools import product

from ifsim.operators.sparse import FUSION_MODES
from ifsim.operators.moe import MoEConfig
from ifsim.serving.prefix_cache import search_cache
from ifsim.serving.traffic import search_traffic
from ifsim.serving.pd import search_pd
from ifsim.execution_engine.cuda import CudaConfig
from ..serving import ServingConfig
from ifsim.model.schema import Model
from ifsim.distributed.plan import Plan
from ifsim.hardware.core import dimensions
from ifsim.serving.schedule import DEFAULT_MAX_NUM_BATCHED_TOKENS, Incompatible
from .api import extended_search


from .evaluate import predict


@extended_search
def search(
    model: Model,
    cards: int,
    *,
    batches=(1, 2, 4, 8, 16, 32, 64),
    max_ttft_ms=None,
    max_tpot_ms=None,
    objective="throughput",
    max_mixed_ms=None,
    chunk_sizes=None,
    kv_split_sizes=None,
    kv_sources=None,
    dsa_fusion_sizes=None,
    dsa_fusion_modes=None,
    moe_chunk_counts=None,
    moe_placements=None,
    ep_policies=None,
    ep_sizes=None,
    migration_policies=None,
    dp_sizes=None,
    dp_policies=None,
    dp_migration_policies=None,
    copy_overlaps=None,
    inflight_limits=None,
    contention_modes=None,
    cuda_graph_modes=None,
    copy_stream_counts=None,
    dma_engine_counts=None,
    arbitrations=None,
    priorities=None,
    tp_sizes=None,
    pp_sizes=None,
    rank_orders=None,
    cp_algorithms=None,
    ring_overlaps=None,
    cp_sizes=None,
    pcp_sizes=None,
    dcp_sizes=None,
    graph_pools=None,
    sm_preemption_modes=None,
    preempt_sm_counts=None,
    pd=None,
    pd_concurrencies=None,
    pd_prefill_plans=None,
    pd_routings=None,
    prefix_cache=None,
    cache_configs=None,
    min_cache_hit_rate=None,
    max_cache_hbm_bytes=None,
    **kwargs,
):
    """Use exactly cards by default. PD may allow spare cards and optimize SLO goodput."""
    dimensions(cards=cards)
    if kwargs.get("traffic") is not None:
        pareto_option = kwargs.pop("pareto", False)
        pareto_metrics_option = kwargs.pop("pareto_metrics", None)
        search_args = locals().copy()
        search_args.pop("pareto_option", None)
        search_args.pop("pareto_metrics_option", None)
        search_args["pareto"] = pareto_option
        search_args["pareto_metrics"] = pareto_metrics_option
        return search_traffic(**search_args)
    if prefix_cache is not None or cache_configs is not None:
        return search_cache(**locals())
    if min_cache_hit_rate is not None or max_cache_hbm_bytes is not None:
        raise ValueError("cache limits require a prefix cache")
    if objective not in ("throughput", "latency") and not (
        pd is not None and objective == "goodput"
    ):
        raise ValueError("use throughput, latency or PD goodput")
    if pd is not None:
        return search_pd(**locals())
    if any(x is not None for x in (pd_concurrencies, pd_prefill_plans, pd_routings)):
        raise ValueError("PD search axes require pd")
    batches = sorted(set(batches))
    for b in batches:
        dimensions(batch=b)
    results = []
    spec = (kwargs.get("experiment") or {}).get("speculation", {})
    if "draft_pool" in spec:
        from ..model.draft import pool_cards

        cards -= pool_cards(spec["draft_pool"])
        if cards < 1:
            return []
    divisors = [i for i in range(1, cards + 1) if cards % i == 0]
    sizes = [kwargs.get("prefill_chunk_size")]
    if chunk_sizes is not None:
        if not chunk_sizes or sizes[0] is not None:
            raise ValueError("supply chunk_sizes or prefill_chunk_size, not both")
        sizes = sorted(set(chunk_sizes))
        for size in sizes:
            dimensions(prefill_chunk_size=size)
    split_sizes = [kwargs.get("kv_splits")]
    if kv_split_sizes is not None:
        if (
            not kv_split_sizes
            or split_sizes[0] is not None
            or kwargs.get("attention_backend") != "split_kv"
        ):
            raise ValueError("kv_split_sizes requires split_kv and no fixed kv_splits")
        split_sizes = sorted(set(kv_split_sizes))
        for splits in split_sizes:
            dimensions(kv_splits=splits)
    fusion_sizes = [kwargs.get("dsa_fusion", 1)]
    if dsa_fusion_sizes is not None:
        if not dsa_fusion_sizes or "dsa_fusion" in kwargs:
            raise ValueError("supply dsa_fusion_sizes or dsa_fusion, not both")
        fusion_sizes = sorted(set(dsa_fusion_sizes))
        for f in fusion_sizes:
            dimensions(dsa_fusion=f)
    modes = [kwargs.get("dsa_fusion_mode", "basic")]
    if dsa_fusion_modes is not None:
        if (
            not dsa_fusion_modes
            or "dsa_fusion_mode" in kwargs
            or any(mode not in FUSION_MODES for mode in dsa_fusion_modes)
        ):
            raise ValueError("supply valid dsa_fusion_modes or a fixed dsa_fusion_mode")
        modes = list(dict.fromkeys(dsa_fusion_modes))
    if dp_sizes is not None and (
        not dp_sizes or any(type(n) is not int or n not in divisors for n in dp_sizes)
    ):
        raise ValueError("dp_sizes must contain positive divisors of cards")
    ep_candidates = divisors
    if ep_sizes is not None:
        if not ep_sizes or any(
            type(n) is not int or n not in divisors for n in ep_sizes
        ):
            raise ValueError("ep_sizes must contain positive divisors of cards")
        ep_candidates = sorted(set(ep_sizes))
    replay = kwargs.get("requests") is not None
    if replay and kwargs.get("routing") == "uniform":
        ep_candidates = [n for n in ep_candidates if n == 1]
    configs = [kwargs.get("moe")]
    # Compare EP=1 and EP>1 with identical routing assumptions in a joint sweep.
    if (
        replay
        and configs[0] is None
        and any(
            n > 1 and model.experts and model.experts % n == 0 for n in ep_candidates
        )
    ):
        configs = [MoEConfig()]
    if moe_chunk_counts is not None or moe_placements is not None:
        cfg = configs[0] or MoEConfig()
        if isinstance(cfg, dict):
            cfg = MoEConfig(**cfg)
        chunks = [cfg.chunks] if moe_chunk_counts is None else moe_chunk_counts
        placements = [cfg.placement] if moe_placements is None else moe_placements
        if not chunks or not placements:
            raise ValueError("empty MoE candidates")
        configs = [
            replace(cfg, chunks=n, placement=place)
            for n, place in dict.fromkeys(product(chunks, placements))
        ]
    policies = [kwargs.get("ep_policy", "least_loaded")]
    if ep_policies is not None:
        if not ep_policies or kwargs.get("requests") is None or "ep_policy" in kwargs:
            raise ValueError("ep_policies requires requests and no fixed ep_policy")
        policies = list(dict.fromkeys(ep_policies))
    serving_options = [kwargs.get("serving")]
    for field, choices in (
        ("migration", migration_policies),
        ("dp_policy", dp_policies),
        ("dp_migration", dp_migration_policies),
        ("copy_overlap", copy_overlaps),
        ("max_inflight", inflight_limits),
        ("contention", contention_modes),
    ):
        if choices is None:
            continue
        if not choices or not replay:
            raise ValueError(f"{field} sweep requires requests and nonempty candidates")
        configs_in = [
            ServingConfig(**x) if isinstance(x, dict) else x or ServingConfig()
            for x in serving_options
        ]
        serving_options = [
            replace(x, **{field: v}) for x in configs_in for v in dict.fromkeys(choices)
        ]
    if any(
        x is not None for x in (copy_overlaps, inflight_limits, contention_modes)
    ) and not (kwargs.get("experiment") or {}).get("pipeline", {}).get("streaming"):
        # No DMA means the overlap setting cannot change the schedule.
        serving_options = list(
            dict.fromkeys(
                replace(x, copy_overlap=0, max_inflight=1, contention="none")
                if x.dp_migration == "off"
                else x
                for x in serving_options
            )
        )
    cuda_options = [kwargs.get("cuda")]
    for field, choices in (
        ("cuda_graph", cuda_graph_modes),
        ("copy_streams", copy_stream_counts),
        ("dma_engines", dma_engine_counts),
        ("arbitration", arbitrations),
        ("priority", priorities),
        ("graph_pool", graph_pools),
        ("sm_preemption", sm_preemption_modes),
        ("preempt_sms", preempt_sm_counts),
    ):
        if choices is None:
            continue
        if not choices or (
            not replay
            and field
            not in ("cuda_graph", "graph_pool", "sm_preemption", "preempt_sms")
        ):
            raise ValueError(f"invalid {field} sweep")
        base_options = [
            CudaConfig(**x) if isinstance(x, dict) else x or CudaConfig()
            for x in cuda_options
        ]
        cuda_options = [
            replace(x, **{field: v})
            for x in base_options
            for v in dict.fromkeys(choices)
        ]
    if sm_preemption_modes is not None:
        cuda_options = [replace(x, cta_schedule=True) for x in cuda_options]
    if graph_pools is not None:
        if cuda_graph_modes is None and not kwargs.get("cuda"):
            cuda_options = [replace(x, cuda_graph=True) for x in cuda_options]
        cuda_options = list(
            dict.fromkeys(
                x if x.cuda_graph else replace(x, graph_pool="off")
                for x in cuda_options
            )
        )

    def candidates(choices):
        if choices is None:
            return divisors
        if not choices:
            raise ValueError("empty TP/PP candidates")
        for n in choices:
            dimensions(degree=n)
        return sorted(set(choices).intersection(divisors))

    fabric = kwargs.get("topology")
    fabrics = [fabric]
    if rank_orders is not None:
        if not fabric or not rank_orders:
            raise ValueError("rank_orders requires topology and nonempty choices")
        fabrics = [replace(fabric, rank_order=x) for x in dict.fromkeys(rank_orders)]
    axes = []
    for choices in (cp_sizes, pcp_sizes, dcp_sizes):
        if choices is None:
            choices = [1]
        if not choices:
            raise ValueError("empty context parallel candidates")
        for value in choices:
            dimensions(degree=value)
        axes.append(sorted(set(choices)))
    for field, choices, default_value in (
        ("cp_algorithm", cp_algorithms, "ring"),
        ("ring_overlap", ring_overlaps, 0.0),
    ):
        if choices is not None and (not choices or field in kwargs):
            raise ValueError("provide either fixed or nonempty sweep for " + field)
        axes.append(list(dict.fromkeys(choices or [kwargs.get(field, default_value)])))
    if kv_sources is not None:
        if not kv_sources or "kv_source" in kwargs:
            raise ValueError("provide either kv_source or nonempty kv_sources")
        sources = [Plan(**s) if isinstance(s, dict) else s for s in kv_sources]
        if not all(isinstance(s, Plan) for s in sources):
            raise ValueError("expected source Plans")
        axes.append(list(dict.fromkeys(sources)))
    else:
        axes.append([kwargs.get("kv_source")])
    for (
        tp,
        pp,
        ep,
        cp,
        pcp,
        dcp,
        algorithm,
        overlap,
        source,
        topo,
        size,
        splits,
        fusion,
        mode,
        cfg,
        ep_policy,
        serving,
        cuda,
    ) in product(
        candidates(tp_sizes),
        candidates(pp_sizes),
        ep_candidates,
        *axes,
        fabrics,
        sizes,
        split_sizes,
        fusion_sizes,
        modes,
        configs,
        policies,
        serving_options,
        cuda_options,
    ):
        if (tp == 1 or cp * pcp == 1) and topo != fabrics[0]:
            continue
        dp, remainder = divmod(cards, tp * pp * ep * cp * pcp)
        if dp_sizes is not None and dp not in dp_sizes:
            continue
        if (
            remainder
            or (
                ep > 1
                and not model.experts
                and not (kwargs.get("experiment") or {})
                .get("architecture", {})
                .get("layers")
            )
            or (ep == 1 and ep_policy != policies[0])
        ):
            continue
        for b in batches:
            try:
                r = predict(
                    model,
                    Plan(tp, pp, dp, ep, b, cp, pcp, dcp),
                    **dict(
                        kwargs,
                        kv_source=source,
                        topology=topo,
                        cp_algorithm=algorithm,
                        ring_overlap=overlap,
                        prefill_chunk_size=size,
                        kv_splits=splits,
                        dsa_fusion=fusion,
                        dsa_fusion_mode=mode,
                        moe=cfg,
                        serving=serving,
                        cuda=cuda,
                        ep_policy=ep_policy,
                    ),
                )
            except Incompatible:
                if (
                    kwargs.get("experiment")
                    or kwargs.get("review_decode")
                    or kwargs.get("requests") is not None
                    or cfg is not None
                ):
                    continue
                break
            if not r.fits:
                if (
                    kwargs.get("experiment")
                    or kwargs.get("review_decode")
                    or cfg is not None
                    or kwargs.get(
                        "max_num_batched_tokens", DEFAULT_MAX_NUM_BATCHED_TOKENS
                    )
                ):
                    continue
                break
            if kwargs.get("target_ttft_ms") is not None and not r.ttft_slo["met"]:
                continue
            if kwargs.get("target_tpot_ms") is not None and not r.tpot_slo["met"]:
                continue
            if max_mixed_ms is not None and (r.mixed_max_ms or 0) > max_mixed_ms:
                continue
            if max_ttft_ms is not None and r.ttft_ms > max_ttft_ms:
                continue
            if max_tpot_ms is not None and (r.tpot_ms or 0) > max_tpot_ms:
                continue
            results.append(r)
    steps = kwargs.get("output", 128) - 1
    if objective == "latency" and kwargs.get("requests") is not None:
        return sorted(
            results, key=lambda r: (r.metrics["latency_ms"]["mean"], -r.output_tps)
        )
    if objective == "latency":
        return sorted(
            results, key=lambda r: (r.ttft_ms + steps * (r.tpot_ms or 0), -r.output_tps)
        )
    return sorted(results, key=lambda r: (-r.output_tps, r.ttft_ms))
