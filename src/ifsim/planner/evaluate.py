"""Static batches and continuous replay with serial pipeline stages."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from math import ceil, fsum

from ifsim.operators.moe import MoEConfig
from ifsim.operators.attention import AttentionConfig
from ..operators.blocks import kv_heads
from ifsim.serving.continuous import simulate
from ifsim.serving.router import replay as replay_scenario
from ifsim.distributed.reshard import _reshard_layout, reshard_kv as reshard_kv
from ifsim.serving.pd import ROUND_ENGINE, KERNEL_ENGINE
from ifsim.distributed.context_layout import ALGORITHMS
from ifsim.distributed.context import split_dense, validate_context
from ifsim.execution_engine.cuda import CudaConfig, Program, as_cuda_config, signature, submission
from ifsim.distributed.fabric import Fabric
from ifsim.execution_engine.graph_pool import GraphPool
from ..serving import ServingConfig
from ifsim.hardware.device import DEVICES, WIDTH, Device
from ifsim.model.schema import Model, preserve_metadata
from ifsim.distributed.plan import Plan
from ifsim.hardware.core import dimensions
from ifsim.hardware.execution import Scenario
from ifsim.distributed.topology import Topology
from ifsim.serving.schedule import (
    DEFAULT_MAX_NUM_BATCHED_TOKENS,
    Incompatible,
    Round,
    schedule,
)
from .api import extended_predict
from ifsim.operators.precision import policy, kv_width

from ..execution_engine.memory import GIB, Memory, memory, kv_row_width

Memory.__module__ = "ifsim.planner"


@dataclass(frozen=True)
class Prediction:
    plan: Plan
    stages: tuple[Memory, ...]
    fits: bool
    ttft_ms: float
    tpot_ms: float | None
    output_tps: float
    prefill_ms: dict
    decode_ms: dict
    prefill_work: dict = field(default_factory=dict)
    decode_work: dict = field(default_factory=dict)
    stage_parameters: tuple = ()
    stage_storage: tuple = ()
    chunk_report: tuple = ()
    mixed_tpot_ms: float | None = None
    mixed_max_ms: float | None = None
    combined_output_tps: float = 0
    prefill_chunk_size: int | None = None
    background_tokens: int = 0
    execution: dict | None = None
    extensions: dict = field(default_factory=dict)
    decode_intervals: tuple = ()

    @property
    def peak(self):
        return max(self.stages, key=lambda s: s.total)


from ..distributed.plan import validate


from ..execution_engine.compiler import (
    Ledger,
    compile_phase,
    cache_conversion as cache_conversion,
)


_operator_work = ContextVar("ifsim_operator_work", default=False)


@contextmanager
def trace_operator_work(enabled=True):
    """Retain per-operator resource counters for continuous rounds in this context."""
    token = _operator_work.set(enabled)
    try:
        yield
    finally:
        _operator_work.reset(token)


@extended_predict
def predict(
    model: Model,
    plan=Plan(),
    *,
    device: Device = DEVICES["h100"],
    prompt=512,
    output=128,
    dtype="bf16",
    kv_dtype="bf16",
    reserve=2.0,
    topology: Topology | None = None,
    block=1,
    prefix=0,
    routing="maximum",
    exact_decode=False,
    chunk=64,
    logits_to_keep=1,
    gather_logits=False,
    detailed=False,
    fused_swiglu=True,
    quant=None,
    quant_overrides=None,
    kv_group_size=None,
    prefill_chunk_size=None,
    gdn_chunk_size=None,
    cached_tokens=0,
    kv_source=None,
    reshard_startup_us=0.0,
    decode_batch=0,
    decode_history=0,
    max_num_batched_tokens=DEFAULT_MAX_NUM_BATCHED_TOKENS,
    decode_steps=None,
    closed_loop=False,
    requests=None,
    serving=None,
    cuda=None,
    ep_policy="least_loaded",
    scheduling_policy="fcfs",
    preemption="recompute",
    max_cache_pages=None,
    target_tpot_ms=None,
    target_ttft_ms=None,
    performance_model="ideal",
    execution_profile=None,
    scenario=None,
    kernel_details=False,
    cp_algorithm="ring",
    ring_overlap=0.0,
    cp_chunk_sizes=None,
    attention_backend="ideal",
    attention_q_tile=64,
    attention_kv_tile=64,
    kv_splits=None,
    page_entry_bytes=4,
    attention_saturation_ctas=None,
    dsa_layout="scattered",
    dsa_fusion=1,
    dsa_sinks=4,
    sliding_window=None,
    dsa_sort="presorted",
    dsa_transaction_bytes=0,
    dsa_gather_latency_ns=0,
    dsa_gather_parallelism=1,
    dsa_fusion_mode="basic",
    dsa_barrier_ns=0,
    moe=None,
    pd=None,
    prefix_cache=None,
    agent=None,
    traffic=None,
    _microbatch=None,
    _round_graph=None,
    _layers=None,
    _streaming=False,
    _speculation=None,
):
    """Estimate serial chunk rounds followed by decode.

    Batch is the foreground count per replica. An optional background cohort
    generates one token per round, through prefill by default. decode_steps
    overrides its lifetime, capped at the foreground completion time.
    The default per-replica token budget includes both phases. Explicit None
    disables it. With closed_loop, clients replace completed requests immediately.
    With requests, target_tpot_ms enables adaptive chunks and protects
    individual inter-token gaps. target_ttft_ms protects the earliest prompt
    deadline. Inspect ttft_slo, tpot_slo and joint_slo separately from memory fits.
    With pd, plan and device describe a Decode instance. PDConfig defines the
    Prefill plan, worker counts, arrivals and shared transfer resources.
    """
    if (
        traffic is not None
        or agent is not None
        or pd is not None
        or prefix_cache is not None
    ):
        return replay_scenario(locals())
    del traffic
    if sliding_window is not None:
        if type(sliding_window) is not int or sliding_window < 0:
            raise ValueError("sliding_window must be a nonnegative integer")
        model = preserve_metadata(model, replace(model, window=sliding_window))
    if isinstance(cuda, dict):
        cuda = as_cuda_config(cuda)
    if cuda is not None and not isinstance(cuda, CudaConfig):
        raise ValueError("expected a CudaConfig or dict")
    sm = cuda if cuda and cuda.schedule_sms else None
    pooled = cuda and cuda.cuda_graph and cuda.graph_pool != "off"
    if sm and performance_model == "ideal":
        performance_model = "hardware_aware"
    from ..hardware import Resources

    resources = Resources.resolve(
        device, performance_model, execution_profile, scenario
    )
    profile, factors = resources.profile, resources.scenario
    if sm and sm.sm_preemption != "off" and sm.preempt_sms > profile.sms:
        raise Incompatible("preempt_sms exceeds available SMs")
    attn = AttentionConfig(
        attention_backend,
        attention_q_tile,
        attention_kv_tile,
        kv_splits,
        page_entry_bytes,
        attention_saturation_ctas,
        dsa_layout,
        dsa_fusion,
        dsa_sinks,
        dsa_sort,
        dsa_transaction_bytes,
        dsa_gather_latency_ns,
        dsa_gather_parallelism,
        dsa_fusion_mode,
        dsa_barrier_ns,
    )
    tiled = attn.backend != "ideal"
    depths = None
    if isinstance(_layers,dict):
        depths,_layers=_layers["depths"],_layers["layers"]
    custom = None
    if _layers is not None:
        from ifsim.model.architecture import compile_layers

        custom = compile_layers(model, plan, _layers)
    shapes = [z for z, _ in custom] if custom else [model]
    has_gdn = (
        any(tag == "linear_attention" for _, tag in custom)
        if custom
        else model.gdn_layers
    )
    shard_dense = not has_gdn and all(split_dense(z, plan) for z in shapes)
    if attn.dsa_enabled and not (any(z.index_top for z in shapes) and tiled):
        raise ValueError("DSA options require a tiled DSA model")
    if dsa_sinks != 4 and dsa_layout != "sink_recent":
        raise ValueError("dsa_sinks requires sink_recent")
    if not tiled and attention_saturation_ctas is not None:
        raise ValueError("attention_saturation_ctas requires a tiled attention backend")
    if cuda and (cuda.copy_streams or cuda.dma_engines) and requests is None:
        raise ValueError("copy streams and DMA queues require requests")
    from .integration import current
    integration=current()
    if integration and integration.operators:
        detailed = True
    cache_domain = None
    if integration and integration.transactions and integration.transactions.state != "phase":
        from ifsim.hardware.cache_state import Domain
        cache_domain = Domain(integration.transactions)
        exact_decode = True
    from .pricing import worker
    worker(resources, plan, dtype, kv_dtype, quant, quant_overrides, performance_model,
           attn.backend, cuda, requests)
    if _speculation and integration:
        _speculation=dict(_speculation,_resources=resources)
    if _speculation and "draft" in _speculation and not hasattr(_speculation["draft"], "price"):
        from ..model.draft import Draft

        _speculation = dict(
            _speculation,
            draft=Draft(
                _speculation["draft"],
                plan,
                device,
                model,
                block,
                requests,
                _speculation.get("draft_pool"),
                resources=resources if integration else None,
            ),
        )
    if isinstance(serving, dict):
        serving = ServingConfig(**serving)
    if serving is not None and (
        requests is None or not isinstance(serving, ServingConfig)
    ):
        raise ValueError("serving requires requests and a ServingConfig")
    if (
        serving
        and serving.dma_policy in ("fair", "joint", "kernel")
        and (not _streaming or serving.contention == "none")
    ):
        raise ValueError("fair DMA requires streaming and hbm or full contention")
    if serving and serving.kv_lookahead is not None and not _streaming:
        raise ValueError("kv_lookahead requires streaming pipeline")
    if serving and serving.migration != "off" and plan.ep < 2:
        raise Incompatible("KV migration requires multiple EP ranks")
    if serving and serving.dp_migration != "off" and plan.dp < 2:
        raise Incompatible("DP migration requires multiple replicas")
    if custom and plan.ep > 1 and not any(z.experts for z in shapes):
        raise Incompatible("EP requires routed layers")
    routes = integration and integration.routing
    if routes:
        if routes.request_routes and requests is None:
            raise Incompatible("request_routes need dynamic request identities")
        exact_decode = True
        moe = MoEConfig() if moe is None else moe
    if requests is not None and plan.ep > 1 and moe is None:
        moe = MoEConfig()
    if isinstance(moe, dict):
        moe = MoEConfig(**moe)
    if moe is not None and (
        not isinstance(moe, MoEConfig)
        or not any(z.experts for z in shapes)
        or routing != "maximum"
    ):
        raise ValueError(
            "grouped MoE requires a routed model, MoEConfig and no legacy routing override"
        )
    if requests is None and (
        ep_policy != "least_loaded" or moe and (moe.hot_schedule or moe.hot_stride)
    ):
        raise ValueError("EP request scheduling and dynamic hotspots require requests")
    cp = plan.context_parallel
    if custom and cp and all(tag == "linear_attention" for _, tag in custom):
        raise Incompatible("context parallelism requires attention layers")
    for z in shapes:
        validate_context(z, plan, attn)
    auto = cp_algorithm == "auto"
    if auto and requests is None:
        raise Incompatible("automatic CP layouts require requests")
    if cp_chunk_sizes is not None:
        if not cp or requests is None or not cp_chunk_sizes:
            raise Incompatible(
                "cp_chunk_sizes needs context parallel requests and nonempty sizes"
            )
        for cap in cp_chunk_sizes:
            dimensions(cp_chunk=cap)
        cp_chunk_sizes = sorted(
            {min(n, prefill_chunk_size or n) for n in cp_chunk_sizes}
        )
    handoff = cp_algorithm == "handoff"
    if handoff and not has_gdn:
        raise Incompatible("handoff requires GDN layers")
    position_shards = cp and any(z.latent or z.window for z in shapes)
    if position_shards and (cp_algorithm != "ring" or ring_overlap):
        raise Incompatible(
            "position-sharded attention uses the default layout without ring overlap"
        )
    if cp_algorithm not in ALGORITHMS or not 0 <= ring_overlap <= 1:
        raise ValueError("invalid cp_algorithm or ring_overlap outside [0, 1]")
    if plan.prefill_ranks == 1 and (cp_algorithm != "ring" or ring_overlap):
        raise Incompatible("alternate layouts and overlap require CP or PCP")
    if cp_algorithm == "ulysses":
        if (
            ring_overlap
            or (model.heads // plan.tp) % plan.prefill_ranks
            or kv_heads(model, plan) % plan.prefill_ranks
        ):
            raise Incompatible(
                "Ulysses requires divisible local Q and KV heads and no ring overlap"
            )
    from ..execution_engine.reservation import charge, aligned_size
    arena = integration.arena if integration else None
    capacity = resources.capacity
    lifecycle = bool(arena and arena.mode != "legacy")
    if lifecycle:
        exact_decode = True
        if _streaming and arena.mode == "simultaneous" and serving and serving.kv_lookahead is None:
            serving = replace(serving, kv_lookahead=0)
        if any(a.stage is not None and a.stage >= plan.pp for a in arena.leases):
            raise Incompatible("lease stage outside PP layout")
    if arena:
        if arena.capacity_bytes:
            capacity = min(capacity, arena.capacity_bytes)
        if lifecycle:
            arena = replace(arena, capacity_bytes=int(capacity))
        if any(a.stage is not None and a.stage >= plan.pp for a in arena.allocations):
            raise Incompatible("arena stage outside PP layout")
    if kernel_details and not (profile or tiled or moe or cp):
        raise ValueError(
            "kernel_details requires hardware_aware, scenario, grouped MoE or tiled attention"
        )
    execution = (
        dict(mode=performance_model, profile=asdict(profile), scenario=asdict(factors))
        if profile
        else None
    )
    if integration:
        execution=execution or dict(mode=performance_model)
        execution['integrated']=integration.describe()
    if cuda:
        execution = execution or dict(mode=performance_model)
        execution["cuda"] = asdict(cuda)
        if requests is None:
            execution["submissions"] = []
    if moe:
        execution = execution or dict(mode=performance_model)
        execution["moe"] = asdict(moe)
        if requests is not None:
            execution["ep_policy"] = ep_policy
        factors = factors or Scenario()
    if cp:
        factors = factors or Scenario()
        execution = execution or dict(mode=performance_model)
        execution["context"] = dict(
            physical_lanes=plan.tp * plan.prefill_ranks,
            kv_copies=plan.tp * plan.prefill_ranks // plan.kv_ranks,
            cp=plan.cp,
            pcp=plan.pcp,
            dcp=plan.dcp,
            prefill_ranks=plan.prefill_ranks,
            kv_ranks=plan.kv_ranks,
            shard_dense=handoff or shard_dense,
            page_span=block * plan.kv_ranks,
            prefill="kv_shard"
            if position_shards
            else cp_algorithm
            if plan.prefill_ranks > 1
            else "local",
            ring_overlap=ring_overlap,
            decode="all_gather_merge" if plan.kv_ranks > 1 else "local",
        )
    if tiled:
        factors = factors or Scenario()
        execution = execution or dict(mode=performance_model)
        execution["attention"] = dict(asdict(attn), block=block, window=model.window)
    if model.o_groups:
        execution = execution or dict(mode=performance_model)
        execution["v41"] = dict(
            compression=model.compress_ratios[:model.layers], kv_sources=model.kv_source_layers,
            index_sources=model.index_source_layers, candidate_source=model.candidate_source_layer,
            sparse_reuse="independent_uniform" if attn.dsa_layout in ("striped","scattered") else "nested",
            sparse_group=attn.dsa_fusion, window_tile=attn.q_tile, output_groups=model.o_groups,
            output_rank=model.o_lora_rank)
    if model.engram_layer_ids:
        execution = execution or dict(mode=performance_model)
        execution["engram"] = dict(
            layer_ids=model.engram_layer_ids,
            table_memory="ram",
            cpu_offload=True,
            prefetch=True,
            prefetch_overlap=0.80,
            host_link_gbs=64.0,
            max_ngram_size=model.engram_max_ngram_size,
            heads=model.engram_n_heads,
            head_dim=model.engram_head_dim,
            hc_mult=model.engram_hc_mult,
        )
    initial_cache = cached_tokens
    importer = None
    if kv_source is not None:
        if isinstance(kv_source, dict):
            kv_source = Plan(**kv_source)
        if not isinstance(kv_source, Plan) or prefix:
            raise ValueError(
                "kv_source requires a source Plan and private cached tokens"
            )
        dimensions(cached_tokens=cached_tokens)
        target = plan
        execution = execution or dict(mode=performance_model)
        execution["kv_source"] = asdict(kv_source)

        @lru_cache(maxsize=128)
        def importer(routes=None):
            from ifsim.distributed.paths import imported
            return imported(integration.network if integration else None, _reshard_layout(
                model,
                kv_source,
                target,
                initial_cache,
                device=device,
                topology=topology,
                kv_dtype=kv_dtype,
                kv_group_size=kv_group_size,
                block=block,
                page_bytes=attn.page_bytes if attn.paged else 0,
                startup_us=reshard_startup_us,
                routes=routes,
                target_depths=depths,
                custom=custom,
            ))

        if requests is not None:
            cached_tokens = 0
    elif reshard_startup_us:
        raise ValueError("reshard_startup_us requires kv_source")
    background_cohort = None
    if requests is not None and custom and decode_batch:
        from ifsim.serving.background import Background

        dimensions(decode_batch=decode_batch)
        if type(decode_history) is not int or decode_history < 0:
            raise ValueError("invalid background history")
        if decode_steps is not None:
            dimensions(decode_steps=decode_steps)
        if (
            max_num_batched_tokens is not None
            and decode_batch >= max_num_batched_tokens
        ):
            raise Incompatible("no room for foreground")
        background_cohort = Background(
            decode_batch,
            decode_history,
            decode_steps,
            plan,
            model,
            block * plan.kv_ranks,
        )
        decode_batch, decode_history, decode_steps = 0, 0, None
    if requests is not None:
        if _streaming and cached_tokens and kv_source is None:
            dimensions(cached_tokens=cached_tokens)
            # Private prefix already resident at admission, no transfer event.
            cached_tokens=0
        if (
            prefix
            or cached_tokens
            or decode_batch
            or decode_history
            or decode_steps is not None
            or logits_to_keep != 1
        ):
            raise ValueError(
                "requests requires private empty caches, no background cohort and last-token logits"
            )
        # Probe resident weights and per-sequence state once, outside the replay clock.
        if serving:
            execution = execution or dict(mode=performance_model)
            execution["serving"] = asdict(serving)
        serving = serving or ServingConfig()
        stream_plan, stream_chunk, budget = (
            plan,
            prefill_chunk_size,
            max_num_batched_tokens,
        )
        plan = replace(plan, batch=1)
        prompt, output, prefill_chunk_size, max_num_batched_tokens = 1, 2, None, None
    elif (
        closed_loop
        or target_ttft_ms is not None
        or target_tpot_ms is not None
        or max_cache_pages is not None
        or scheduling_policy != "fcfs"
        or preemption != "recompute"
    ):
        raise ValueError("continuous scheduling options require requests")
    if gdn_chunk_size is not None:
        if chunk != 64 and chunk != gdn_chunk_size:
            raise ValueError("conflicting GDN chunk lengths")
        chunk = gdn_chunk_size
    dimensions(chunk=chunk)
    dimensions(prompt=prompt, output=output, block=block)
    if type(logits_to_keep) is not int or not 0 <= logits_to_keep <= prompt:
        raise ValueError("logits_to_keep must be in [0, prompt]")
    logits = logits_to_keep or prompt
    detailed = detailed or bool(model.layer_types)
    if routing not in ("uniform", "maximum"):
        raise ValueError("routing must be uniform or maximum")
    if (
        type(prefix) is not int
        or not 0 <= prefix <= prompt
        or (prefix and model.window)
    ):
        raise ValueError(
            "shared prefix requires full attention and 0 <= prefix <= prompt"
        )
    m, p = model, plan
    if not 0 <= reserve < device.gib:
        raise ValueError("reserve must be in [0, capacity) GiB")
    if prompt + output > m.context:
        raise ValueError("Request exceeds context length")
    if kv_dtype not in ("fp16", "bf16", "fp8", "int8"):
        raise ValueError("Unsupported KV precision")
    if dtype == "nvfp4" and quant is None:
        quant, dtype = dtype, "bf16"
    if (quant is not None or quant_overrides) and dtype != "bf16":
        raise ValueError(
            "use quant instead of combining quantization with a legacy dtype"
        )
    default = policy(quant) if quant is not None else None
    overrides = {key: policy(q) for key, q in (quant_overrides or {}).items()}
    if any(not isinstance(key, str) or not key for key in overrides):
        raise ValueError("expected string override names")
    used = set()
    tensor, base = resources.compute(dtype), resources.compute()
    w, kv = WIDTH[dtype], kv_width(m, kv_dtype, kv_group_size)
    if custom:
        if prefix and any(z.window for z in shapes):
            raise Incompatible("shared prefix with windowed layers")
        for z, tag in custom:
            validate(z, p if z.experts else replace(p, ep=1))
    else:
        validate(m, p)
    rounds = tuple(
        schedule(
            p.batch,
            prompt,
            logits,
            m.context,
            prefill_chunk_size=prefill_chunk_size,
            cached_tokens=cached_tokens,
            decode_batch=decode_batch,
            decode_history=decode_history,
            max_num_batched_tokens=max_num_batched_tokens,
            decode_steps=decode_steps,
        )
    )
    active_steps = (
        min(decode_steps or len(rounds), len(rounds) + output - 1)
        if decode_batch
        else 0
    )
    if decode_history + active_steps > m.context:
        raise Incompatible("background decode exceeds context")
    overlap_steps = max(0, active_steps - len(rounds))
    if topology:
        placement = topology.placement(p)
        if cp:
            execution["context"].update(placement)
    vocab = ceil(m.vocab / p.tp)
    edge = (m.vocab if m.engram_layer_ids else vocab) * m.hidden
    from ..model.graph import compile_model

    graph = compile_model(
        m,
        p,
        overrides=(*overrides, *(f"{i}.routes" for i in range(m.layers))) if routes else overrides,
        depths=depths,
        preempt=sm.preempt_layer if sm else None,
        custom=custom,
    )
    keys, groups = graph.keys, graph.groups
    counts = [node.routed for node in graph.layers]
    quiet = replace(sm, sm_preemption="off", cta_schedule=True) if sm else None
    if custom:
        audit = [dict(spec, weights={}, prefill={}, cache_bytes=0) for spec in _layers]
    states, storage = {}, {}
    head_key = ("head", "")

    layer_usage = {}
    ledger = Ledger(states, storage, used, audit if custom else None, layer_usage)
    operator_work = _operator_work.get()
    phase = compile_phase(
        ledger,
        graph=graph,
        integration=integration,
        pooled=pooled,
        factors=factors,
        model=model,
        p=p,
        sm=sm,
        quiet=quiet,
        w=w,
        detailed=detailed,
        groups=groups,
        custom=custom,
        kv_dtype=kv_dtype,
        routing=routing,
        chunk=chunk,
        fused_swiglu=fused_swiglu,
        decode_batch=decode_batch,
        head_key=head_key,
        gather_logits=gather_logits,
        kernel_details=kernel_details,
        operator_work=operator_work,
        default=default,
        position_shards=position_shards,
        dtype=dtype,
        attn=attn,
        cp=cp,
        block=block,
        ring_overlap=ring_overlap,
        tiled=tiled,
        tensor=tensor,
        _speculation=_speculation,
        topology=topology,
        moe=moe,
        overrides=overrides,
        kv_group_size=kv_group_size,
        shard_dense=shard_dense,
        auto=auto,
        cp_algorithm=cp_algorithm,
        device=device,
        resources=resources,
    )
    seen_graphs = set()
    static_pools = []

    def submit_static(program, times, batch, segment, work, weight=1):
        if not cuda:
            static_pools.append((None, segment, batch[0] == "decode", work["attention_workspace_bytes"],
                                 work["moe_workspace_bytes"], work["checkpoint_bytes"], layer_usage.copy(), work))
            return
        path = program.expand(keys, p.pp, graph.depths)
        key = signature(path, batch) if cuda.cuda_graph else None
        info = submission(
            cuda, len(path), key not in seen_graphs, batch[0] == "decode", weight
        )
        seen_graphs.add(key)
        if pooled or lifecycle:
            static_pools.append(
                (
                    key if pooled and info["mode"] == "graph" else None,
                    segment,
                    batch[0] == "decode",
                    work["attention_workspace_bytes"],
                    work["moe_workspace_bytes"],
                    work["checkpoint_bytes"],
                    layer_usage.copy(), work,
                )
            )
        times["cuda_submit"] += info["overhead_ms"]
        if cuda.kernel_trace:
            from ..execution_engine.graph import schedule as run_dag, serial_graph

            info["dag"] = run_dag(serial_graph(path))
            info["program"] = [
                dict(
                    stage=k,
                    layer=i,
                    op=op.name,
                    isolated_ms=op.ms,
                    stream="comm" if op.local or op.remote else "compute",
                    **({"cta": op.cta} if op.cta else {}),
                )
                for k, i, op in path
            ]
        execution["submissions"].append(dict(**info, batch=batch, weight=weight))

    pre, pre_work = Counter(), Counter()
    reports = []
    for i, segment in enumerate(rounds, 1):
        program = Program() if (routes or cache_domain or cuda or integration and (integration.trace or integration.ledger)) and requests is None else None
        if cache_domain and program:
            program.cache = cache_domain.preview()
        times, work, selected = phase(segment.query, False, segment, step=i-1 if routes else 0, program=program)
        if program and program.routes:
            execution.setdefault("routes", []).extend(program.routes)
        if program and program.cache:
            program.cache.commit()
        if program and cuda or lifecycle and requests is None:
            submit_static(
                program,
                times,
                ("prefill", segment.query, segment.decode_batch, segment.logits_rows),
                segment,
                work,
            )
        if integration and program and program.breakdown:
            execution.setdefault('integrated_trace',[]).append(dict(program.breakdown,index=i))
        if importer and requests is None and i == 1:
            event = importer()
            execution["reshard"] = event
            times["kv_reshard"] = event["ms"]
            work["kv_reshard_bytes"] = event["bytes"]
            work["local_ms"] += event["read_ms"] + event["write_ms"]
        pre.update(times)
        for name, value in work.items():
            if name.startswith(("integrated_tensor_peak_", "integrated_tensor_extent_", "integrated_tensor_live_", "integrated_accumulator_peak_")) or name.endswith(".state_bytes") or name in (
                "cp_pair_imbalance_max",
                "checkpoint_bytes",
                "attention_workspace_bytes",
                "moe_workspace_bytes",
                "moe_max_imbalance",
                "moe_peak_expert_rows",
                "moe_max_expert_imbalance",
            ):
                pre_work[name] = max(pre_work[name], value)
            else:
                pre_work[name] += value
        reports.append(
            dict(
                index=i,
                **vars(segment),
                history_read_bytes=work["history_read_bytes"],
                background_core_ms=work["background_core_ms"],
                tokens=p.batch * segment.query + segment.decode_batch,
                ms=sum(times.values()),
                linear_ms=work["linear_ms"],
                attention_ms=sum(
                    times[n]
                    for n in (
                        "attention",
                        "v41_prefill", "v41_decode", "mla_prefill",
                        "mla_decode",
                        "split_kv_reduce",
                        "cp_softmax_merge",
                        "dsa_union",
                    )
                ),
                **(
                    {
                        "index_ms": times["index_score"]
                        + times["index_topk"]
                        + times["index_sort"]
                    }
                    if tiled and m.index_top
                    else {}
                ),
                delta_ms=times["delta_chunk"] + times["delta_step"],
                matrix_bytes=work["matrix_bytes"],
                hbm_bytes=work["hbm_bytes"],
                state_read_bytes=work["state_read_bytes"],
                communication_ms=max(
                    0, sum(times.values()) - work["local_ms"] - times["cuda_submit"]
                )
                if p.cards > 1 or importer
                else 0,
                flops=work["flops"],
                ops_ms=dict(times),
                **({'integrated':{k[11:]:v for k,v in work.items() if k.startswith('integrated_')}} if integration else {}),
                **(
                    {"moe": {k: v for k, v in work.items() if k.startswith("moe_")}}
                    if moe
                    else {}
                ),
                **(
                    {
                        "attention": {
                            k: v for k, v in work.items() if k.startswith("attention_")
                        }
                    }
                    if tiled or cp
                    else {}
                ),
                **({"kernels": selected} if selected else {}),
            )
        )
    if unused := overrides.keys() - used:
        raise ValueError(f"unknown linear overrides: {sorted(unused)}")
    moe_workspace = pre_work["moe_workspace_bytes"]
    if output > 1 and (
        moe or (m.latent or custom) and (default or overrides) or overlap_steps
    ):
        _, probe, _ = phase(
            prompt + 1,
            True,
            Round(
                0,
                1,
                decode_batch if overlap_steps else 0,
                decode_history + len(rounds),
                0,
            ),
        )
        moe_workspace = max(moe_workspace, probe["moe_workspace_bytes"])
        if moe and 0 < overlap_steps < output - 1:
            moe_workspace = max(
                moe_workspace, phase(prompt + 1, True)[1]["moe_workspace_bytes"]
            )

    def layer_memory(
        j, last, scratch, segments, att_bytes, expert_bytes, decoding=False, current_rows=None
    ):
        z, tag = custom[j]
        return memory(
            z,
            p,
            current_rows or prompt,
            1 if current_rows else output,
            0,
            kv_width(z, kv_dtype, kv_group_size),
            reserve,
            1,
            int(bool(z.experts)),
            scratch,
            block,
            prefix,
            segments,
            int(tag == "linear_attention"),
            audit[j]["state_bytes"],
            logits,
            gather_logits,
            last,
            chunk,
            segments[0].decode_history + 1 if current_rows else decode_history + active_steps,
            attention_config=attn,
            custom_tag=tag,
            handoff=handoff,
            dense_split=shard_dense,
            decoding=decoding,
            moe_workspace=expert_bytes,
            attention_workspace=att_bytes,
        )

    stages, metadata, params, layout = [], [], [], []
    start = 0
    head_q = overrides.get("lm_head", default)
    tied_copy = (
        m.tied and p.pp == 1 and (head_q is None or head_q.weight in ("bf16", "fp16"))
    )
    for i in range(p.pp):
        depth = graph.depths[i]
        routed = sum(counts[start : start + depth])
        gdn_count = m.layer_types[start : start + depth].count("linear_attention")
        last = i == p.pp - 1
        if custom:
            gdn_count = sum(
                tag == "linear_attention" for _, tag in custom[start : start + depth]
            )
        entries = [storage[key] for key in keys[start : start + depth]]
        start += depth
        if last and not tied_copy:
            entries.append(storage[head_key])
        extra = (edge if i == 0 else 0) + (m.hidden if last else 0)
        summary = Counter(parameters=extra, payload=extra * w)
        for entry in entries:
            summary.update(entry)
        params.append(summary.pop("parameters"))
        summary["scratch"] = max(entry["scratch"] for entry in entries)
        metadata.append(dict(summary))
        weight_bytes = summary["payload"] + summary["scales"] + summary["zeros"]
        if last and _speculation is not None and "draft_pool" not in _speculation:
            weight_bytes += (
                _speculation["draft"].memory
                if "draft" in _speculation
                else 2 * m.hidden * ceil(m.vocab / p.tp) * _speculation.get("heads", 1)
            )
        layout.append((weight_bytes, depth, routed, gdn_count, last))
        stages.append(
            memory(
                m,
                p,
                prompt,
                output,
                weight_bytes,
                kv,
                reserve,
                depth,
                routed,
                summary["scratch"],
                block,
                prefix,
                rounds,
                gdn_count,
                states.get("linear_attention", 0),
                logits,
                gather_logits,
                last,
                chunk,
                decode_history + active_steps,
                attention_config=attn,
                handoff=handoff,
                attention_workspace=pre_work["attention_workspace_bytes"],
                moe_workspace=moe_workspace,
            )
        )
        if custom:
            cache = activation = table = 0
            for j in range(start - depth, start):
                z, tag = custom[j]
                mem = layer_memory(
                    j,
                    last,
                    summary["scratch"],
                    rounds,
                    audit[j]["attention_workspace_bytes"],
                    audit[j].get("expert_workspace_bytes", 0),
                )
                if attn.paged and tag != "linear_attention":
                    entries = p.batch * ceil(
                        min(prompt + output - 1, z.window or z.context)
                        / (block * p.kv_ranks)
                    )
                    entries += decode_batch * ceil(
                        min(decode_history + active_steps, z.window or z.context)
                        / (block * p.kv_ranks)
                    )
                    size = entries * attn.page_bytes
                    mem = replace(mem, cache=mem.cache - min(size, table))
                    table = max(table, size)
                cache += mem.cache
                activation = max(activation, mem.activation)
                audit[j].update(
                    stage=i,
                    cache_bytes=mem.cache,
                    storage=dict(storage[keys[j]]),
                    kv_ranks=1 if tag == "linear_attention" else p.kv_ranks,
                    dense_ranks=p.prefill_ranks if handoff or shard_dense else 1,
                )
            stages[-1] = replace(stages[-1], cache=cache, activation=activation)

    def checkpoint_at(index, size):
        if not size or sm.preempt_layer is None:
            return size
        start = sum(x[1] for x in layout[:index])
        return size if start <= sm.preempt_layer < start + layout[index][1] else 0

    if requests is not None:
        pools = (
            [GraphPool(cuda, p.pp, p.ep, capacity, arena) for _ in range(p.dp)]
            if pooled
            else None
        )

        prefix_pool = None
        if _streaming and integration and integration.prefix:
            from ifsim.serving.fleet import running
            if running.get():
                prefix_pool=running.get().prefix
        if prefix_pool:
            if max_cache_pages is not None:
                max_cache_pages -= prefix_pool.slots * prefix_pool.layout.pages
                if max_cache_pages < 1:
                    raise Incompatible("prefix pool leaves no private KV pages")
            geometry=[]
            for i, (_, depth, _, gdn, _) in enumerate(layout):
                state = gdn*states.get("linear_attention",0)
                stride = (depth-gdn)*kv_row_width(m,p)*kv
                if custom:
                    subset=[(z,tag,item) for (z,tag),item in zip(custom,audit)
                            if item["stage"]==i]
                    state=sum(item["state_bytes"] for _,tag,item in subset if tag=="linear_attention")
                    stride=sum(kv_row_width(z,p)*kv_width(z,kv_dtype,kv_group_size)
                               for z,tag,_ in subset if tag!="linear_attention")
                geometry.append(prefix_pool.layout.pages*(block*stride+(attn.page_bytes if attn.paged and stride else 0))+state)
            prefix_pool.geometry=geometry

        from .pricing import active as pricing_audit
        payloads = (pricing_audit.get() or {}).get("inputs")
        auxiliary = None
        round_work = (pricing_audit.get() or {}).get("round_work")
        if round_work and not payloads:
            from ifsim.model.inputs import Inputs
            payloads = (Inputs(), {}, {})
        if payloads and integration:
            from ifsim.model.inputs import Domain as InputDomain
            auxiliary = InputDomain(payloads, m, p, [row[1] for row in layout], resources, integration)

        def evaluate_rank(rank, lanes, pages, paused, sources, step, stages, algorithm,owners):
            t = sources[rank]
            segment = Round(0, t, 0, 0, sum(x.emit for x in lanes))
            program = (
                Program() if auxiliary or routes or cache_domain or cuda or _microbatch or requests is KERNEL_ENGINE or integration and (integration.trace or integration.ledger) else None
            )
            if routes:
                program.owners=owners
            if lanes:
                if cache_domain:
                    replica = getattr(evaluate, "replica", getattr(fixed_round, "replica", 0))
                    program.cache = cache_domain.preview(replica, rank, lanes)
                times, work, selected = phase(
                    t,
                    False,
                    segment,
                    lanes,
                    sources,
                    step,
                    stages if not stages else None,
                    rank,
                    program,
                    algorithm,
                )
            else:
                # No local attention. This rank can still receive remote rows
                # and retain KV for paused streams.
                times, selected = {}, []
                work = Counter(
                    conversion_scratch=max(s["rank_scratch"][rank] for s in stages),
                    moe_workspace_bytes=max(
                        s["rank_workspace"][rank]
                        for s in stages
                        if "rank_workspace" in s
                    ),
                )
            local = [
                memory(
                    m,
                    p,
                    t,
                    0,
                    weights,
                    kv,
                    reserve,
                    depth,
                    routed,
                    work["conversion_scratch"],
                    block,
                    0,
                    [segment],
                    gdn_count,
                    states.get("linear_attention", 0),
                    1,
                    gather_logits,
                    last,
                    chunk,
                    lanes=lanes,
                    reserved_pages=pages,
                    paused=paused,
                    attention_config=attn,
                    handoff=algorithm == "handoff",
                    attention_workspace=work["attention_workspace_bytes"],
                    moe_workspace=work["moe_workspace_bytes"],
                )
                for weights, depth, routed, gdn_count, last in layout
            ]
            if custom:
                offset = 0
                for i, (_, depth, _, _, last) in enumerate(layout):
                    cache = activation = 0
                    table = False
                    for j in range(offset, offset + depth):
                        z, tag = custom[j]
                        scratch, att, experts = (
                            layer_usage[keys[j]]
                            if lanes
                            else (
                                work["conversion_scratch"],
                                0,
                                work["moe_workspace_bytes"],
                            )
                        )
                        if lanes and j == m.layers - 1:
                            scratch = max(scratch, layer_usage.get(head_key, (0,))[0])
                        mem = memory(
                            z,
                            p,
                            t,
                            0,
                            0,
                            kv_width(z, kv_dtype, kv_group_size),
                            reserve,
                            1,
                            int(bool(z.experts)),
                            scratch,
                            block,
                            0,
                            [segment],
                            int(tag == "linear_attention"),
                            audit[j]["state_bytes"],
                            1,
                            gather_logits,
                            j == m.layers - 1,
                            chunk,
                            lanes=lanes,
                            reserved_pages=pages,
                            paused=paused,
                            attention_config=attn,
                            handoff=algorithm == "handoff",
                            attention_workspace=att,
                            moe_workspace=experts,
                            custom_tag=tag,
                            dense_split=shard_dense,
                        )
                        cache += mem.cache
                        if attn.paged and tag != "linear_attention":
                            if table:
                                cache -= pages * attn.page_bytes
                            table = True
                        activation = max(activation, mem.activation)
                    local[i] = replace(local[i], cache=cache, activation=activation)
                    offset += depth
            if work["checkpoint_bytes"]:
                local = [
                    replace(x, checkpoint=checkpoint_at(i, work["checkpoint_bytes"]))
                    for i, x in enumerate(local)
                ]
            if integration and (integration.tensors or integration.access):
                from ifsim.model.inventory import ensure_live
                local = ensure_live(local, work)
            pending = [program.cache] if program and program.cache else []
            if auxiliary:
                replica = getattr(evaluate, "replica", getattr(fixed_round, "replica", 0))
                extra = auxiliary.preview(replica, rank, lanes, local, program, times, work)
                if not extra:
                    return None
                local, action = extra
                pending.append(action)
            if prefix_pool:
                from .pricing import applied
                applied("prefix")
                available=1-integration.events.hbm_reserved if integration.events else 1
                local=prefix_pool.price(program,lanes,work,times,local,base.hbm*available,integration)
            if integration and integration.ledger and program and (auxiliary or prefix_pool):
                from ..execution_engine.ownership import late_kernels
                late_kernels(program, work)
            allocation = []
            if arena and not pooled:
                local, allocation = charge(local, arena, p.pp)
            peak = max(local, key=lambda x: x.total)
            if peak.total > capacity:
                return None
            # In the legacy path CUDA emits a different operation order than
            # the shape-only estimator. Round contention needs the same exact
            # clock for both, including on Python versions before 3.12.
            # Integrated traces already have a common settled event order.
            duration = sum(times.values()) if integration else fsum(times.values())
            return dict(
                ms=duration,
                tokens=t,
                logits_rows=segment.logits_rows,
                peak_bytes=peak.total,
                peak_stage=vars(peak),
                **({'integrated_memory':allocation} if allocation else {}),
                **({'_integrated_stages': [vars(z) for z in local]} if integration and requests is KERNEL_ENGINE else {}),
                ops_ms=dict(times),
                **({'integrated':{k[11:]:v for k,v in work.items() if k.startswith('integrated_')}} if integration else {}),
                **({"_program": program.expand(keys, p.pp, graph.depths)} if program and (cuda or _microbatch or requests is KERNEL_ENGINE) else {}),
                **({"integrated_trace": program.breakdown} if program and program.breakdown else {}),
                **({"routes": program.routes} if program and program.routes else {}),
                **({"_cache_pending": pending} if pending else {}),
                **({"inputs": action.bill} if auxiliary else {}),
                **({"_stage_memory": local} if pooled else {}),
                **({"kernels": selected} if selected else {}),
                work={k: v for k, v in work.items() if operator_work or "." not in k},
            )

        # The cost of a plain continuous round depends on lane shapes and owned
        # pages. IDs, queue times and previous choices never cross this cache.
        memoizable = (integration and not auxiliary and not cache_domain and not (integration.trace or integration.ledger or cuda or _microbatch
                      or kernel_details or custom or _round_graph or _speculation or moe
                      or requests is KERNEL_ENGINE or requests is ROUND_ENGINE or auto
                      or p.ep != 1 or prefix_pool))
        if memoizable:
            from copy import deepcopy

            @lru_cache(maxsize=2048)
            def memo(lanes, pages, paused):
                return fixed_round([(lanes, pages, paused)], 0, cp_algorithm)

        def evaluate(parts, step):
            if memoizable:
                lanes,pages,paused = parts[0]
                from ..serving.continuous import Lane
                shape=tuple(Lane(str(i),x.history,x.query,x.decode,x.emit,x.replay,x.tree)
                            for i,x in enumerate(lanes))
                return deepcopy(memo(shape,pages,paused))
            if not auto:
                return fixed_round(parts, step, cp_algorithm)
            if all(x.decode for lanes, _, _ in parts for x in lanes):
                return {"_layouts": {"decode": fixed_round(parts, step, "ring")}}
            choices = ["ring", "contiguous", "zigzag"]
            if not ring_overlap and not (
                (m.heads // p.tp) % p.prefill_ranks or kv_heads(m, p) % p.prefill_ranks
            ):
                choices.append("ulysses")
            if has_gdn:
                choices.append("handoff")
            return {"_layouts": {a: fixed_round(parts, step, a) for a in choices}}

        def fixed_round(parts, step, algorithm, split=True):
            # Each source prices its own attention and dense work. Every path
            # includes the same group-wide MoE barriers; charge that path once.
            sources = tuple(sum(x.query for x in lanes) for lanes, _, _ in parts)
            stages = [] if moe else None
            costs = {}
            owners=tuple(tuple((l.id,l.history+j,j) for l in group for j in range(l.query))
                         for group,_,_ in parts) if routes and routes.request_routes else ()
            for rank in sorted(range(p.ep), key=lambda i: not sources[i]):
                lanes, pages, paused = parts[rank]
                cost = evaluate_rank(
                    rank, lanes, pages, paused, sources, step, stages, algorithm, owners
                )
                if cost is None:
                    return None
                if _round_graph is not None and lanes:
                    from ifsim.execution_engine.graph import price_round_graph

                    price_round_graph(cost, lanes, _round_graph)
                costs[rank] = cost
            critical = max(costs, key=lambda i: costs[i]["ms"])
            result = dict(costs[critical])
            if arena and not pooled and (lifecycle or p.ep > 1):
                # The slowest rank can differ from the rank with the memory peak.
                result["integrated_memory"] = [dict(a, rank=i) for i in range(p.ep)
                                               for a in costs[i]["integrated_memory"]]
            if cache_domain or auxiliary:
                result["_cache_pending"] = [v for c in costs.values() for v in c.get("_cache_pending", ())]
            if pooled:
                result["_stage_memory"] = [
                    x for i in range(p.ep) for x in costs[i]["_stage_memory"]
                ]
            if serving.contention != "none" and serving.dp_migration != "off":
                result["rank_traffic"] = [
                    (
                        w.get("integrated_hbm_bytes", w.get("hbm_bytes", 0) + w.get("checkpoint_traffic", 0)),
                        w.get("intra_bytes", 0) + w.get("link_bytes", 0),
                        w.get("inter_bytes", 0),
                    )
                    for w in (costs[i]["work"] for i in range(p.ep))
                ]
            if moe:
                peak_rank = max(costs, key=lambda i: costs[i]["peak_bytes"])
                peak = costs[peak_rank]
                fraction, offset = moe.hotspot(step, max(z.experts for z in shapes))
                received = [
                    sum(g["rank_rows"][i] * g["layers"] for g in stages)
                    for i in range(p.ep)
                ]
                result.update(
                    tokens=sum(sources),
                    logits_rows=sum(c["logits_rows"] for c in costs.values()),
                    peak_bytes=peak["peak_bytes"],
                    peak_stage=peak["peak_stage"],
                    ep=dict(
                        step=step,
                        source_tokens=sources,
                        critical_source=critical,
                        source_ms=[costs[i]["ms"] for i in range(p.ep)],
                        peak_rank=peak_rank,
                        rank_peak_bytes=[costs[i]["peak_bytes"] for i in range(p.ep)],
                        rank_workspace=[
                            costs[i]["work"]["moe_workspace_bytes"] for i in range(p.ep)
                        ],
                        rank_assignments=received,
                        imbalance=max(received) * p.ep / sum(received),
                        hot_fraction=fraction,
                        hot_offset=offset,
                        stages=stages,
                    ),
                )
            if _microbatch:
                from ifsim.execution_engine.pipeline import round_pipeline

                rows = []
                for cost in costs.values():
                    row = [0.0] * p.pp
                    for stage, _, op in cost["_program"]:
                        row[stage] += op.ms
                    rows.append(row)
                if _streaming and serving.contention != "none":
                    traffic = []
                    for rank in range(p.ep):
                        per_stage = [[0.0, 0.0, 0.0] for _ in range(p.pp)]
                        for stage, _, kernel in costs[rank]["_program"]:
                            for i, volume in enumerate(
                                (kernel.hbm, kernel.local, kernel.remote)
                            ):
                                per_stage[stage][i] += volume
                        traffic.append(per_stage)
                    result["_stage_traffic"] = traffic
                    if serving.dma_policy == "kernel":
                        result["_rank_programs"] = [
                            costs[i]["_program"] for i in range(p.ep)
                        ]
                result["_profile"] = list(map(max, zip(*rows)))
                if split and not _streaming:
                    return round_pipeline(
                        result,
                        parts,
                        _microbatch,
                        cuda,
                        lambda group: fixed_round(group, step, algorithm, False),
                    )
            return result

        if requests is ROUND_ENGINE or requests is KERNEL_ENGINE:
            return fixed_round

        def transfer(job, dst, queue, replica=None):
            # Direct page-to-page DMA. Source pages stay live until the barrier.
            def rows(n):
                return min(n, m.window or n)

            valid = rows(job.context)
            # Each logical page spans one physical page per KV owner.
            span = block * p.kv_ranks
            pages = ceil(valid / span)
            lanes = p.tp * p.prefill_ranks
            copies = lanes // p.kv_ranks
            first = job.context - valid
            shard_rows = [
                len(range(first + (r - first) % p.kv_ranks, job.context, p.kv_ranks))
                for r in range(p.kv_ranks)
            ]
            critical_rows = max(shard_rows)
            stage_totals = []
            resident = [j for j in queue if j.context] + [job]
            required = sum(
                ceil(
                    rows(
                        j.planned_context
                        if preemption == "none"
                        and serving.kv_lookahead is None
                        and _speculation is None
                        else j.context
                    )
                    / span
                )
                for j in resident
            )
            if max_cache_pages is not None and required > max_cache_pages:
                return None
            width = kv_row_width(m, p)
            entry = attn.page_bytes if attn.paged else 0
            payload = recurrent = tables = 0
            stage_bytes = []
            peaks = []
            replica = job.replica if replica is None else replica
            for weights, depth, _, gdn, _ in layout:
                state = gdn * states.get("linear_attention", 0)
                stride = (depth - gdn) * width * kv
                if custom:
                    subset = [
                        (z, tag, item)
                        for (z, tag), item in zip(custom, audit)
                        if item["stage"] == len(peaks)
                    ]
                    state = sum(
                        item["state_bytes"]
                        for _, tag, item in subset
                        if tag == "linear_attention"
                    )
                    stride = sum(
                        kv_row_width(z, p) * kv_width(z, kv_dtype, kv_group_size)
                        for z, tag, _ in subset
                        if tag != "linear_attention"
                    )
                table = entry if depth > gdn else 0
                tables += table
                recurrent += state
                payload += critical_rows * stride + state
                stage_bytes.append((critical_rows * stride + state, pages * table))
                stage_totals.append(valid * stride * copies + state * lanes)
                cache = required * (block * stride + table) + len(resident) * state
                if prefix_pool:
                    cache += prefix_pool.geometry[len(peaks)]*prefix_pool.slots
                pool = pools[replica].reserved[dst * p.pp + len(peaks)] if pooled else 0
                peaks.append(Memory(weights, cache, 0, reserve * GIB, graph_pool=pool))
            peaks, allocation = charge(peaks, arena, p.pp)
            peak = max(peaks, key=lambda x: x.total)
            if peak.total > capacity:
                return None
            # The destination preserves TP/CP/PCP ownership. DCP reuses TP.
            src_gpu = (job.replica * p.pp * p.ep + job.source) * lanes
            dst_gpu = (replica * p.pp * p.ep + dst) * lanes
            remote = bool(
                topology
                and src_gpu // topology.per_node != dst_gpu // topology.per_node
            )
            rate = topology.network_rate(p) if remote else base.link
            link_ms = 1000 * payload / rate
            paths = []
            if integration and integration.network and integration.network.paths:
                from ifsim.distributed.paths import service
                link_ms = 0.
                for stage, (n, _) in enumerate(stage_bytes):
                    base_ms = 1000 * n / rate
                    offset = stage * p.ep * lanes
                    elapsed, use, volumes = service(integration.network, "migrate", [
                        (src_gpu + offset + i, dst_gpu + offset + i, stage_totals[stage] / lanes)
                        for i in range(lanes)], base_ms)
                    paths.append(dict(ms=elapsed, load=use, path_bytes=volumes,
                                      share=base_ms/elapsed if elapsed else 1.))
                    link_ms += elapsed
            hbm_ms = 1000 * (2 * payload + pages * tables) / base.hbm
            return dict(
                rows=valid,
                pages=pages,
                bytes=sum(stage_totals),
                inter_node=remote,
                shard_rows=shard_rows,
                physical_lanes=lanes,
                kv_copies=copies,
                stage_total_bytes=stage_totals,
                **({"path_stages": paths} if paths else {}),
                critical_bytes=payload,
                stage_bytes=stage_bytes,
                rate_Bps=rate,
                startup_ms=serving.startup_us / 1000,
                state_bytes=recurrent * lanes,
                kv_bytes=sum(stage_totals) - recurrent * lanes,
                destination_pages=required,
                destination_peak_bytes=peak.total,
                **({'integrated_memory':allocation} if allocation else {}),
                pinned_pages=ceil(rows(job.planned_context) / span)
                if preemption == "none"
                else pages,
                destination_stage=vars(peak),
                link_ms=link_ms,
                hbm_ms=hbm_ms,
                ms=serving.startup_us / 1000 + link_ms + hbm_ms,
            )

        def import_cost(parts, replica):
            routes = []
            for j, (lanes, _, _) in enumerate(parts):
                count = sum(l.history == initial_cache and not l.decode for l in lanes)
                if count:
                    dst = replica * p.ep + j
                    routes.append((dst % (kv_source.dp * kv_source.ep), dst, count))
            return importer(tuple(routes)) if routes else None

        evaluate.arena = arena if lifecycle else None
        result = simulate(
            requests,
            stream_plan,
            m,
            evaluate,
            budget=budget,
            chunk=stream_chunk,
            background=background_cohort,
            speculation=_speculation,
            streaming=_microbatch if _streaming else None,
            policy=scheduling_policy,
            preemption=preemption,
            max_pages=max_cache_pages,
            block=block * p.kv_ranks,
            target=target_tpot_ms,
            ttft=target_ttft_ms,
            closed_loop=closed_loop,
            serving=serving,
            transfer=transfer,
            fabric=Fabric(p, base, topology),
            cuda=cuda,
            pools=pools,
            import_cost=import_cost if importer else None,
            cached=initial_cache,
            ep_policy=ep_policy,
            auto_cp=auto,
            cp_chunks=cp_chunk_sizes,
            dynamic=bool(routes or moe and (moe.hot_schedule or moe.hot_stride)),
        )
        if integration:
            result.metrics["integrated"]=integration.describe()
        if custom:
            result.metrics["architecture"] = dict(
                layers=[
                    dict(spec, stage=item["stage"], storage=item["storage"])
                    for spec, item in zip(_layers, audit)
                ],
                stage_parameters=params,
                stage_storage=metadata,
            )
        if cache_domain:
            execution["l2_snapshot"] = cache_domain.snapshot()
        return replace(result, execution=execution)
    if integration and integration.ledger:
        execution["integrated_exact_decode"] = exact_decode
    # Decode positions are prompt+1 ... prompt+output-1.
    intervals = []
    dec, dec_work = Counter(), Counter()
    for offset, length, bg in (
        (0, overlap_steps, decode_batch),
        (overlap_steps, output - 1 - overlap_steps, 0),
    ):
        if not length:
            continue
        # Sample the midpoint of each constant-batch interval independently.
        start = offset + 1
        mid = start + (length - 1) // 2
        steps = (
            range(start, start + length)
            if exact_decode
            else range(mid, mid + 2 - length % 2)
        )
        for step in steps:
            segment = (
                Round(0, 1, bg, decode_history + len(rounds) + step - 1, 0)
                if bg
                else None
            )
            program = Program() if routes or cache_domain or cuda or integration and (integration.trace or integration.ledger) else None
            if cache_domain:
                program.cache = cache_domain.preview()
            times, work, selected = phase(prompt + step, True, segment, step=step-1 if routes else 0, program=program)
            if program and program.routes:
                execution.setdefault("routes", []).extend(program.routes)
            if cache_domain:
                program.cache.commit()
            if integration and program and program.breakdown:
                execution.setdefault('integrated_trace',[]).append(dict(program.breakdown,step=step,weight=length/len(steps)))
            if program and cuda or lifecycle:
                submit_static(
                    program,
                    times,
                    ("decode", bg),
                    Round(
                        prompt + step - 1,
                        1,
                        bg,
                        decode_history + len(rounds) + step - 1,
                        p.batch + bg,
                    ),
                    work,
                    length / len(steps),
                )
            if exact_decode:
                intervals.append(sum(times.values()))
            if selected:
                execution.setdefault("decode_samples", []).append(
                    dict(
                        step=step,
                        weight=length / len(steps) / (output - 1),
                        kernels=selected,
                    )
                )
            for totals, values in ((dec, times), (dec_work, work)):
                for name, value in values.items():
                    if name.startswith(("integrated_tensor_peak_", "integrated_tensor_extent_", "integrated_tensor_live_", "integrated_accumulator_peak_")) or name in (
                        "cp_pair_imbalance_max",
                        "checkpoint_bytes",
                        "attention_workspace_bytes",
                        "moe_workspace_bytes",
                        "moe_max_imbalance",
                        "moe_peak_expert_rows",
                        "moe_max_expert_imbalance",
                    ):
                        totals[name] = max(totals[name], value)
                    else:
                        totals[name] += value * length / len(steps) / (output - 1)
    if cuda:
        submissions = execution["submissions"]
        execution["cuda_totals"] = dict(
            captures=sum(x["captured"] for x in submissions),
            replays=round(
                sum(x["weight"] for x in submissions if x["mode"] == "graph")
            ),
            kernels=round(sum(x["kernels"] * x["weight"] for x in submissions)),
            overhead_ms=sum(x["overhead_ms"] * x["weight"] for x in submissions),
        )
    if sm:
        execution["sm_totals"] = {
            k: pre_work[k] + (output - 1) * dec_work[k]
            for k in (
                "cta_blocks",
                "cta_waves",
                "sm_preemptions",
                "sm_delay_ms",
                "checkpoint_traffic",
            )
        }
        execution["sm_totals"]["checkpoint_bytes"] = max(
            pre_work["checkpoint_bytes"], dec_work["checkpoint_bytes"]
        )
    if (
        cp
        and not pooled
        and attn.backend != "split_kv"
        and dec_work["attention_workspace_bytes"]
        > pre_work["attention_workspace_bytes"]
    ):
        extra = (
            dec_work["attention_workspace_bytes"]
            - pre_work["attention_workspace_bytes"]
        )
        stages = [
            replace(s, activation=s.activation + extra) if depth > gdn else s
            for s, (_, depth, _, gdn, _) in zip(stages, layout)
        ]
    if pooled or lifecycle:
        pool = GraphPool(cuda, p.pp)
        peaks = [replace(x, activation=0) for x in stages]
        concurrent = [None] * p.pp
        resident = []
        for seqno, (key, seg, decode, att_bytes, expert_bytes, checkpoint, usage, bill) in enumerate(static_pools):
            info = execution["submissions"][seqno] if cuda else {}
            rows_now = seg.history + seg.query if lifecycle else None
            local = []
            start = 0
            for i, (weights, depth, routed, gdn_count, last) in enumerate(layout):
                if custom:
                    peak = cache_now = table_now = 0
                    for j in range(start, start + depth):
                        scratch, att, experts = usage[keys[j]]
                        if last and j == model.layers - 1:
                            scratch = max(scratch, usage.get(head_key, (0,))[0])
                        mem = layer_memory(
                            j,
                            j == model.layers - 1,
                            scratch,
                            [seg],
                            att,
                            experts,
                            decode, rows_now,
                        )
                        cache_now += mem.cache
                        if lifecycle and attn.paged and custom[j][1] != "linear_attention":
                            z = custom[j][0]
                            entries = p.batch * ceil(min(rows_now, z.window or z.context) / (block * p.kv_ranks))
                            entries += seg.decode_batch * ceil(min(seg.decode_history+1, z.window or z.context) / (block*p.kv_ranks))
                            size = entries * attn.page_bytes
                            cache_now -= min(size, table_now)
                            table_now = max(size, table_now)
                        peak = max(peak, mem.activation)
                    local.append(
                        replace(
                            stages[i],
                            cache=cache_now if lifecycle else stages[i].cache,
                            activation=peak,
                            checkpoint=checkpoint_at(i, checkpoint),
                        )
                    )
                    start += depth
                    continue
                # Retain the static planner's full-length KV bound. Only
                # temporary workspace is owned by a captured graph.
                mem = memory(
                    m,
                    p,
                    rows_now or prompt,
                    1 if rows_now else output,
                    weights,
                    kv,
                    reserve,
                    depth,
                    routed,
                    metadata[i]["scratch"],
                    block,
                    prefix,
                    [seg],
                    gdn_count,
                    states.get("linear_attention", 0),
                    logits,
                    gather_logits,
                    last,
                    chunk,
                    seg.decode_history + 1 if lifecycle else decode_history + active_steps,
                    attention_config=attn,
                    handoff=handoff,
                    attention_workspace=att_bytes,
                    moe_workspace=expert_bytes,
                    decoding=decode,
                )
                local.append(
                    replace(
                        stages[i],
                        cache=mem.cache if lifecycle else stages[i].cache,
                        activation=mem.activation,
                        checkpoint=checkpoint_at(i, checkpoint),
                    )
                )
            if integration and (integration.tensors or integration.access):
                from ifsim.model.inventory import ensure_live
                local = ensure_live(local, bill if lifecycle else (dec_work if decode else pre_work))
            priced, pending = pool.preview(key, local)
            pool.commit(pending)
            if lifecycle:
                from ..execution_engine.reservation import physical_size
                row = [physical_size(m0, arena, i) for i, m0 in enumerate(priced)]
                resident.append(dict(round=seqno, rows=rows_now, bytes=row,
                                     kv=[x.cache for x in priced], pool=list(pool.reserved)))
                for i, n in enumerate(row):
                    if concurrent[i] is None or n > physical_size(concurrent[i], arena, i):
                        concurrent[i] = priced[i]
                priced = [replace(x, cache=max(x.cache, base.cache)) for x, base in zip(priced, stages)]
            info["pool_bytes"] = max(pool.reserved)
            if custom:
                info["pool_by_stage"] = list(pool.reserved)
                info["workspace_by_stage"] = [x.activation for x in local]
            if arena:
                # Compare aligned peaks, keep only the logical winner for final charging.
                if not arena.allocations:
                    peaks = [max((a, b), key=lambda x: aligned_size(x, arena)) for a,b in zip(peaks,priced)]
                else:
                    a,_=charge(peaks, arena, p.pp)
                    b,_=charge(priced, arena, p.pp)
                    peaks=[prev if left.total>=right.total else update
                           for prev,update,left,right in zip(peaks,priced,a,b)]
            else:
                peaks = [max(a, b, key=lambda x: x.total) for a, b in zip(peaks, priced)]
        stages = peaks
        if pooled:
            execution["cuda_totals"]["pool_bytes_by_stage"] = pool.reserved
        if lifecycle:
            execution["residency"] = dict(
                mode=arena.mode, rounds=resident,
                simultaneous_bytes=[physical_size(x, arena, i) for i, x in enumerate(concurrent)],
                reserved_bytes=[physical_size(x, arena, i) for i, x in enumerate(peaks)])
            if arena.mode == "simultaneous":
                stages = concurrent
    elif sm:
        checkpoint = max(pre_work["checkpoint_bytes"], dec_work["checkpoint_bytes"])
        stages = [
            replace(x, checkpoint=checkpoint_at(i, checkpoint))
            for i, x in enumerate(stages)
        ]
    if integration and (integration.tensors or integration.access) and not pooled and not lifecycle:
        from ifsim.model.inventory import ensure_live
        stages = ensure_live(stages, pre_work, dec_work)
    if arena:
        stages, allocation = charge(stages, arena, p.pp)
        execution["integrated_memory"] = allocation
        execution["integrated_capacity_bytes"] = capacity
    if cache_domain:
        execution["l2_snapshot"] = cache_domain.snapshot()
    ttft, step = sum(pre.values()), sum(dec.values())
    tps = 1000 * p.requests * output / (ttft + (output - 1) * step)
    mixed = [r["ms"] for r in reports if r["decode_batch"]]
    mixed_mean = sum(mixed) / len(mixed) if mixed else None
    mixed_max = max(mixed, default=None)
    bg_tokens = decode_batch * active_steps * p.dp * p.ep
    combined = tps * (1 + bg_tokens / (p.requests * output))
    return Prediction(
        p,
        tuple(stages),
        all(s.total <= capacity for s in stages),
        ttft,
        step if output > 1 else None,
        tps,
        dict(pre),
        dict(dec),
        dict(pre_work),
        dict(dec_work),
        tuple(params),
        tuple(metadata),
        tuple(reports),
        mixed_mean,
        mixed_max,
        combined,
        prefill_chunk_size,
        bg_tokens,
        execution,
        decode_intervals=tuple(intervals),
        extensions={
            "architecture": dict(
                layers=audit,
                total_local_parameters=sum(params),
                stage_parameters=params,
                stage_storage=metadata,
            )
        }
        if custom
        else {},
    )
