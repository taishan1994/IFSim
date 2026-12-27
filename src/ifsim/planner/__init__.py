"""Static batches and continuous replay with serial pipeline stages."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from itertools import product
from math import ceil, log2

from ifsim.operators.sparse import FUSION_MODES, causal_count
from ifsim.operators.moe import MoEConfig, grouped_cost
from ifsim.operators.latent import latent_cost
from ifsim.operators.attention import AttentionConfig, attention_cost, local_splits, nested_workspace
from ifsim.operators.hybrid_kernels import causal_conv1d, chunk_gated_delta_rule
from ..operators.blocks import Op, kv_heads, layer, packed_layer, lm_head, vocab_parallel_embedding
from ..continuous import simulate
from ..reshard import reshard_kv
from ..prefix_cache import search_cache
from ..stochastic import simulate as simulate_agent
from ..traffic import simulate as simulate_traffic, search_traffic
from ..pd import ROUND_ENGINE, KERNEL_ENGINE, run_pd, search_pd
from ..context_kv import sharded_ops
from ..context_layout import ALGORITHMS, hidden_ms
from ..context import context_ops, split_dense, validate_context
from ..cuda import CudaConfig, Program, ordered, signature, submission
from ..fabric import Fabric
from ..graph_pool import GraphPool
from ifsim.hardware.residency import attention_grid
from ..serving import ServingConfig
from ..config import DEVICES, WIDTH, Device, Model, Plan
from ..core import Work, dimensions
from ifsim.hardware.execution import Scenario, kernel_cost, resolve_execution
from ifsim.operators.kernels import rmsnorm, p2p
from ..theory import Topology
from ..schedule import DEFAULT_MAX_NUM_BATCHED_TOKENS, Incompatible, Round, schedule
from ..extensions import extended_predict, extended_search
from ifsim.operators.precision import policy, quantized_linear, kv_width

GIB = 2**30


@dataclass(frozen=True)
class Memory:
    weights: float
    cache: float
    activation: float
    reserve: float
    graph_pool: float = 0
    checkpoint: float = 0

    @property
    def total(self):
        return sum(vars(self).values())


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


def validate(m, p):
    if m.layer_types and (m.key_heads % p.tp or m.value_heads % p.tp):
        raise Incompatible("TP must split GDN key and value heads evenly")
    if p.pp > m.layers or m.heads % p.tp:
        raise Incompatible("PP exceeds layers or TP cannot split attention heads")
    if not m.latent and max(p.tp, m.kv_heads) % min(p.tp, m.kv_heads):
        raise Incompatible("KV heads cannot be split or replicated evenly")
    if (not m.experts and p.ep > 1) or m.experts % p.ep:
        raise Incompatible("Experts cannot be split across EP ranks")
    dense = m.intermediate if not m.experts or m.dense_first or m.frequency > 1 else 0
    if any(d % p.tp for d in (dense, m.expert_dim, m.shared_dim)):
        raise Incompatible("TP must divide FFN dimensions")


def cache_conversion(op, m, p, seq, decode, group, history=0):
    """One FP16 scale per local group, including tails."""
    cols = m.latent+m.rope if m.latent else m.dim
    vectors = p.batch if m.latent else 2*p.batch*kv_heads(m, p)
    writes = reads = 0
    if m.latent and m.window:
        history = min(history, m.window-1)
        if decode:
            seq = min(seq, m.window)
    if op.name == "cache_store" or (op.name in ("attention","tree_attention") and not decode):
        writes = vectors*(1 if decode else ceil(seq/p.kv_ranks))
        if op.name in ("attention","tree_attention"):
            reads = vectors*(min(history, m.window-1) if m.window else history)
    elif op.name == "latent_read":
        reads = vectors*history
    elif op.name == "attention" and decode:
        reads = vectors*(min(seq, m.window or seq)-1)
    elif op.name == "mla_decode":
        reads = vectors*(min(seq, m.index_top or seq)-1 if m.window else min(seq-1, m.index_top or seq-1))
    elif op.name == "index_score":
        cols = m.index_dim
        reads = p.batch*(seq-int(not m.window) if decode else seq+history)
    else:
        return op
    aux = (4*writes+2*reads)*cols
    scales = 2*(writes+reads)*ceil(cols/group)
    if op.name == "cache_store" and m.index_dim:
        aux += 4*writes*m.index_dim
        scales += 2*writes*ceil(m.index_dim/group)
    return replace(op, work=replace(op.work, auxiliary_ops=aux,
                                    hbm_bytes=op.work.hbm_bytes+scales))


def kv_row_width(m, p):
    return m.latent+m.rope+m.index_dim if m.latent else 2*kv_heads(m, p)*m.dim


def memory(m, p, seq, output, weight_bytes, kv, reserve, layers, routed, scratch_extra,
           block, prefix, rounds, gdn_count=0, state=0, logits=1, gather=False, last=True, chunk=64, background_length=0,
           lanes=None, reserved_pages=None, paused=0,
           attention_config=None, attention_workspace=0, moe_workspace=0, decoding=False, handoff=False, custom_tag=None, dense_split=None):
    # The last sampled token is never fed back through the model.
    rows = seq+max(output-1, 0)
    row = kv_row_width(m, p)
    rows = min(rows, m.window or rows)
    page_span = block*p.kv_ranks
    blocks = p.batch*ceil(rows/page_span) - (p.batch-1)*(prefix//page_span)
    bg = rounds[0].decode_batch
    blocks += bg*ceil(min(background_length, m.window or background_length)/page_span)
    if lanes is not None:
        blocks = reserved_pages
        state *= len(lanes)+paused
    cache = blocks*block*(layers-gdn_count)*row*kv + gdn_count*state
    if attention_config and layers > gdn_count:
        if attention_config.paged:
            # Logical page table entries are not shared even for shared KV payloads.
            entries = blocks+(p.batch-1)*(prefix//page_span)
            cache += entries*attention_config.page_bytes
        if lanes is None and attention_config.backend == "split_kv":
            def workspace(batch, length):
                span = min(length, m.window or length)
                if m.index_top:
                    span = min(span, m.index_top)
                if p.kv_ranks > 1:
                    owned = ceil(min(length, m.window or length)/p.kv_ranks)
                    candidates = min(owned, m.index_top)
                    if m.index_top:
                        owned = (ceil(span/p.kv_ranks) if attention_config.dsa_layout in ("scattered", "recent")
                                 else candidates)
                    bh = batch*(m.heads//p.tp)*p.dcp
                    scratch = nested_workspace(bh, m.latent or m.dim, p.kv_ranks,
                                               local_splits(attention_config, owned), p.dcp)
                    if m.latent and p.dcp > 1:
                        scratch += 2*bh*m.rope
                    if m.index_top:
                        scratch = max(scratch, 8*batch*(p.kv_ranks*candidates+span))
                    return scratch
                splits = local_splits(attention_config, span)
                return batch*(m.heads//p.tp)*splits*((m.latent or m.dim)+2)*4 if splits > 1 else 0
            attention_workspace = max(attention_workspace,
                                      workspace(p.batch, seq+output-1) if output > 1 else 0,
                                      workspace(bg, background_length))
        if (not lanes and attention_config.dsa_sort == "radix" and m.index_top > 1
                and (not m.window or m.window > m.index_top)):
            # The last Decode position may cross K after the midpoint sample.
            if output > 1 and seq+output-1 > m.index_top:
                attention_workspace = max(attention_workspace, 4*p.batch*m.index_top)
            if background_length > m.index_top:
                attention_workspace = max(attention_workspace, 4*bg*m.index_top)
        scratch_extra += attention_workspace
    # Peak scratch estimate for unfused projections and routing.
    degree = p.prefill_ranks if handoff or (split_dense(m, p) if dense_split is None else dense_split) else 1
    if lanes is not None:
        t = sum(ceil(x.query/degree) for x in lanes)
    else:
        t = max(p.batch*ceil(r.query/degree)+r.decode_batch for r in rounds)
    h = m.hidden
    heads = m.heads//p.tp
    qkv = (heads*(m.nope+m.rope+m.nope+m.value) + m.latent+m.rope+m.q_rank
           if m.latent else (heads+2*kv_heads(m, p))*m.dim)
    if m.layer_types or custom_tag:
        qkv = 2*(heads+kv_heads(m, p))*m.dim if layers > gdn_count else 0
        if gdn_count:
            qkv = max(qkv, 2*(m.key_heads*m.key_dim+m.value_heads*(m.value_dim+1))//p.tp)
    ffn = 3*m.intermediate//p.tp if routed < layers else 0
    if routed:
        ffn = max(ffn, 3*m.shared_dim//p.tp, m.experts if moe_workspace else
                  m.top*(2*h+3*m.expert_dim//p.tp)+m.experts)
    scratch = 2*t*(2*h+max(qkv, ffn))
    if routed and moe_workspace:
        scratch = max(scratch, 2*t*(2*h+m.experts)+moe_workspace)
    if not decoding and m.latent and (lanes or len(rounds) > 1 or rounds[0].history):
        def expanded_rows(q, history):
            return ceil((q+(min(history, m.window-1) if m.window else history))/p.cp)
        expanded = (sum(expanded_rows(x.query, x.history) for x in lanes if not x.decode) if lanes
                    else p.batch*max(expanded_rows(r.query, r.history) for r in rounds))
        # Historical latent rows are expanded again for each prefill chunk.
        scratch = max(scratch, 2*(t*(2*h+heads*(m.nope+m.rope)+m.latent+m.rope+m.q_rank)
                                 + expanded*heads*(m.nope+m.value)))
    if m.index_top:
        scores = max(max(p.batch*r.query*(r.history+r.query),
                         r.decode_batch*(r.decode_history+1)) for r in rounds)
        scores = max(scores, bg*background_length)
        if lanes:
            scores = sum(x.query*(x.history+x.query) for x in lanes)
        index_bytes = 4*scores
        if p.context_parallel or m.window or (attention_config and attention_config.backend != "ideal"):
            def index_space(q, history, decode=False):
                window = m.window or history+q
                if p.context_parallel:
                    owners = p.kv_ranks if decode else p.cp
                    queries = q if decode else ceil(q/p.pcp)
                    local = ceil(min(window, history+q)/owners)
                    # Bound all rows by the last visible span. With multiple
                    # owners candidate IDs are included in the gather workspace.
                    return queries*(4*local+(8*min(local, m.index_top) if owners == 1 else 0))
                valid = causal_count(history, q, window)
                selected = causal_count(history, q, min(window, m.index_top))
                return 4*valid+8*selected
            if lanes:
                index_bytes = sum(index_space(x.query, x.history, x.decode) for x in lanes)
            else:
                index_bytes = max(p.batch*index_space(r.query, r.history) for r in rounds)
                index_bytes = max(index_bytes, bg*index_space(1, max(0, background_length-1), True),
                                  p.batch*index_space(1, seq+output-2, True) if output > 1 else 0)
        scratch = max(scratch, index_bytes+2*t*(2*h+m.index_heads*m.index_dim))
    if gdn_count:
        # Two FP32 chunk matrices plus transformed K and V for all padded chunks.
        padded = 0 if decoding else p.batch*ceil(max(r.query for r in rounds)/(degree*chunk))*chunk
        if lanes:
            padded = sum(ceil(x.query/(degree*chunk))*chunk for x in lanes if not x.decode)
        scratch = max(scratch, 4*padded*(m.value_heads//p.tp)*(2*chunk+m.key_dim+m.value_dim)
                      + 2*t*(2*h+qkv))
    if last or (not m.layer_types and logits == 1 and not gather):
        projected = max(r.logits_rows for r in rounds)
        scratch = max(scratch, 2*projected*ceil(m.vocab/p.tp)*(p.tp if gather else 1))
    return Memory(weight_bytes, cache, scratch+scratch_extra, reserve*GIB)


@extended_predict
def predict(model: Model, plan=Plan(), *, device: Device = DEVICES["h100"],
            prompt=512, output=128, dtype="bf16", kv_dtype="bf16", reserve=2.0,
            topology: Topology | None = None, block=1, prefix=0, routing="maximum",
            exact_decode=False, chunk=64, logits_to_keep=1, gather_logits=False,
            detailed=False, fused_swiglu=True, quant=None, quant_overrides=None, kv_group_size=None,
            prefill_chunk_size=None, gdn_chunk_size=None, cached_tokens=0, kv_source=None, reshard_startup_us=0.,
            decode_batch=0, decode_history=0, max_num_batched_tokens=DEFAULT_MAX_NUM_BATCHED_TOKENS,
            decode_steps=None, closed_loop=False,
            requests=None, serving=None, cuda=None, ep_policy="least_loaded", scheduling_policy="fcfs", preemption="recompute", max_cache_pages=None,
            target_tpot_ms=None, target_ttft_ms=None, performance_model="ideal",
            execution_profile=None, scenario=None, kernel_details=False,
            cp_algorithm="ring", ring_overlap=0., cp_chunk_sizes=None,
            attention_backend="ideal", attention_q_tile=64, attention_kv_tile=64,
            kv_splits=None, page_entry_bytes=4, attention_saturation_ctas=None,
            dsa_layout="scattered", dsa_fusion=1, dsa_sinks=4, sliding_window=None,
            dsa_sort="presorted", dsa_transaction_bytes=0, dsa_gather_latency_ns=0,
            dsa_gather_parallelism=1, dsa_fusion_mode="basic", dsa_barrier_ns=0, moe=None, pd=None, prefix_cache=None, agent=None, traffic=None, _microbatch=None, _round_graph=None, _layers=None, _streaming=False, _speculation=None):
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
    if traffic is not None:
        return simulate_traffic(**locals())
    del traffic
    if agent is not None:
        return simulate_agent(**locals())
    if pd is not None or prefix_cache is not None:
        return run_pd(**locals())
    if sliding_window is not None:
        if type(sliding_window) is not int or sliding_window < 0:
            raise ValueError("sliding_window must be a nonnegative integer")
        model = replace(model, window=sliding_window)
    if isinstance(cuda, dict):
        cuda = CudaConfig(**cuda)
    if cuda is not None and not isinstance(cuda, CudaConfig):
        raise ValueError("expected a CudaConfig or dict")
    sm = cuda if cuda and cuda.schedule_sms else None
    pooled = cuda and cuda.cuda_graph and cuda.graph_pool != "off"
    if sm and performance_model == "ideal":
        performance_model = "hardware_aware"
    from ..hardware import Resources
    resources = Resources.resolve(device, performance_model, execution_profile, scenario)
    profile, factors = resources.profile, resources.scenario
    if sm and sm.sm_preemption != "off" and sm.preempt_sms > profile.sms:
        raise Incompatible("preempt_sms exceeds available SMs")
    attn = AttentionConfig(attention_backend, attention_q_tile, attention_kv_tile,
                           kv_splits, page_entry_bytes, attention_saturation_ctas, dsa_layout,
                           dsa_fusion, dsa_sinks, dsa_sort, dsa_transaction_bytes,
                           dsa_gather_latency_ns, dsa_gather_parallelism, dsa_fusion_mode, dsa_barrier_ns)
    tiled = attn.backend != "ideal"
    custom = None
    if _layers is not None:
        from ..extensions.architecture import compile_layers
        custom = compile_layers(model, plan, _layers)
    shapes = [z for z, _ in custom] if custom else [model]
    has_gdn = any(tag == "linear_attention" for _, tag in custom) if custom else model.gdn_layers
    shard_dense = not has_gdn and all(split_dense(z, plan) for z in shapes)
    if attn.dsa_enabled and not (any(z.index_top for z in shapes) and tiled):
        raise ValueError("DSA options require a tiled DSA model")
    if dsa_sinks != 4 and dsa_layout != "sink_recent":
        raise ValueError("dsa_sinks requires sink_recent")
    if not tiled and attention_saturation_ctas is not None:
        raise ValueError("attention_saturation_ctas requires a tiled attention backend")
    if cuda and (cuda.copy_streams or cuda.dma_engines) and requests is None:
        raise ValueError("copy streams and DMA queues require requests")
    if _speculation and "draft" in _speculation:
        from ..model.draft import Draft
        _speculation = dict(_speculation, draft=Draft(_speculation["draft"], plan, device, model, block, requests, _speculation.get("draft_pool")))
    if isinstance(serving, dict):
        serving = ServingConfig(**serving)
    if serving is not None and (requests is None or not isinstance(serving, ServingConfig)):
        raise ValueError("serving requires requests and a ServingConfig")
    if serving and serving.dma_policy in ("fair","joint","kernel") and (not _streaming or serving.contention == "none"):
        raise ValueError("fair DMA requires streaming and hbm or full contention")
    if serving and serving.kv_lookahead is not None and not _streaming:
        raise ValueError("kv_lookahead requires streaming pipeline")
    if serving and serving.migration != "off" and plan.ep < 2:
        raise Incompatible("KV migration requires multiple EP ranks")
    if serving and serving.dp_migration != "off" and plan.dp < 2:
        raise Incompatible("DP migration requires multiple replicas")
    if custom and plan.ep>1 and not any(z.experts for z in shapes):
        raise Incompatible("EP requires routed layers")
    if requests is not None and plan.ep > 1 and moe is None:
        moe = MoEConfig()
    if isinstance(moe, dict):
        moe = MoEConfig(**moe)
    if moe is not None and (not isinstance(moe, MoEConfig) or not any(z.experts for z in shapes) or routing != "maximum"):
        raise ValueError("grouped MoE requires a routed model, MoEConfig and no legacy routing override")
    if requests is None and (ep_policy != "least_loaded" or moe and (moe.hot_schedule or moe.hot_stride)):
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
            raise Incompatible("cp_chunk_sizes needs context parallel requests and nonempty sizes")
        for cap in cp_chunk_sizes:
            dimensions(cp_chunk=cap)
        cp_chunk_sizes = sorted({min(n, prefill_chunk_size or n) for n in cp_chunk_sizes})
    handoff = cp_algorithm == "handoff"
    if handoff and not has_gdn:
        raise Incompatible("handoff requires GDN layers")
    position_shards = cp and any(z.latent or z.window for z in shapes)
    if position_shards and (cp_algorithm != "ring" or ring_overlap):
        raise Incompatible("position-sharded attention uses the default layout without ring overlap")
    if cp_algorithm not in ALGORITHMS or not 0 <= ring_overlap <= 1:
        raise ValueError("invalid cp_algorithm or ring_overlap outside [0, 1]")
    if plan.prefill_ranks == 1 and (cp_algorithm != "ring" or ring_overlap):
        raise Incompatible("alternate layouts and overlap require CP or PCP")
    if cp_algorithm == "ulysses":
        if ring_overlap or (model.heads//plan.tp) % plan.prefill_ranks or kv_heads(model, plan) % plan.prefill_ranks:
            raise Incompatible("Ulysses requires divisible local Q and KV heads and no ring overlap")
    if kernel_details and not (profile or tiled or moe or cp):
        raise ValueError("kernel_details requires hardware_aware, scenario, grouped MoE or tiled attention")
    execution = (dict(mode=performance_model, profile=asdict(profile), scenario=asdict(factors))
                 if profile else None)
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
        execution["context"] = dict(physical_lanes=plan.tp*plan.prefill_ranks,
                                    kv_copies=plan.tp*plan.prefill_ranks//plan.kv_ranks,
                                    cp=plan.cp, pcp=plan.pcp, dcp=plan.dcp,
                                    prefill_ranks=plan.prefill_ranks, kv_ranks=plan.kv_ranks,
                                    shard_dense=handoff or shard_dense, page_span=block*plan.kv_ranks,
                                    prefill="kv_shard" if position_shards else cp_algorithm if plan.prefill_ranks > 1 else "local", ring_overlap=ring_overlap,
                                    decode="all_gather_merge" if plan.kv_ranks > 1 else "local")
    if tiled:
        factors = factors or Scenario()
        execution = execution or dict(mode=performance_model)
        execution["attention"] = dict(asdict(attn), block=block, window=model.window)
    initial_cache = cached_tokens
    importer = None
    if kv_source is not None:
        if isinstance(kv_source, dict):
            kv_source = Plan(**kv_source)
        if not isinstance(kv_source, Plan) or prefix:
            raise ValueError("kv_source requires a source Plan and private cached tokens")
        dimensions(cached_tokens=cached_tokens)
        target = plan
        execution = execution or dict(mode=performance_model)
        execution["kv_source"] = asdict(kv_source)

        @lru_cache(maxsize=128)
        def importer(routes=None):
            return reshard_kv(model, kv_source, target, initial_cache, device=device,
                              topology=topology, kv_dtype=kv_dtype, kv_group_size=kv_group_size,
                              block=block, page_bytes=attn.page_bytes if attn.paged else 0,
                              startup_us=reshard_startup_us, routes=routes, custom=custom)
        if requests is not None:
            cached_tokens = 0
    elif reshard_startup_us:
        raise ValueError("reshard_startup_us requires kv_source")
    background_cohort = None
    if requests is not None and custom and decode_batch:
        from ..extensions.background import Background
        dimensions(decode_batch=decode_batch)
        if type(decode_history) is not int or decode_history<0:
            raise ValueError("invalid background history")
        if decode_steps is not None:
            dimensions(decode_steps=decode_steps)
        if max_num_batched_tokens is not None and decode_batch>=max_num_batched_tokens:
            raise Incompatible("no room for foreground")
        background_cohort = Background(decode_batch,decode_history,decode_steps,plan,model,block*plan.kv_ranks)
        decode_batch, decode_history, decode_steps = 0, 0, None
    if requests is not None:
        if prefix or cached_tokens or decode_batch or decode_history or decode_steps is not None or logits_to_keep != 1:
            raise ValueError("requests requires private empty caches, no background cohort and last-token logits")
        # Probe resident weights and per-sequence state once, outside the replay clock.
        if serving:
            execution = execution or dict(mode=performance_model)
            execution["serving"] = asdict(serving)
        serving = serving or ServingConfig()
        stream_plan, stream_chunk, budget = plan, prefill_chunk_size, max_num_batched_tokens
        plan = replace(plan, batch=1)
        prompt, output, prefill_chunk_size, max_num_batched_tokens = 1, 2, None, None
    elif (closed_loop or target_ttft_ms is not None or target_tpot_ms is not None or max_cache_pages is not None
          or scheduling_policy != "fcfs" or preemption != "recompute"):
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
    if type(prefix) is not int or not 0 <= prefix <= prompt or (prefix and model.window):
        raise ValueError("shared prefix requires full attention and 0 <= prefix <= prompt")
    m, p = model, plan
    if not 0 <= reserve < device.gib:
        raise ValueError("reserve must be in [0, capacity) GiB")
    if prompt+output > m.context:
        raise ValueError("Request exceeds context length")
    if kv_dtype not in ("fp16", "bf16", "fp8", "int8"):
        raise ValueError("Unsupported KV precision")
    if dtype == "nvfp4" and quant is None:
        quant, dtype = dtype, "bf16"
    if (quant is not None or quant_overrides) and dtype != "bf16":
        raise ValueError("use quant instead of combining quantization with a legacy dtype")
    default = policy(quant) if quant is not None else None
    overrides = {key: policy(q) for key, q in (quant_overrides or {}).items()}
    if any(not isinstance(key, str) or not key for key in overrides):
        raise ValueError("expected string override names")
    used = set()
    tensor, base = resources.compute(dtype), resources.compute()
    w, kv = WIDTH[dtype], kv_width(m, kv_dtype, kv_group_size)
    cost_for = lru_cache(maxsize=None)(quantized_linear)
    compute_hw = lru_cache(maxsize=None)(resources.compute)
    if custom:
        if prefix and any(z.window for z in shapes):
            raise Incompatible("shared prefix with windowed layers")
        for z, tag in custom:
            validate(z, p if z.experts else replace(p, ep=1))
    else:
        validate(m, p)
    rounds = tuple(schedule(p.batch, prompt, logits, m.context, prefill_chunk_size=prefill_chunk_size,
                            cached_tokens=cached_tokens, decode_batch=decode_batch,
                            decode_history=decode_history, max_num_batched_tokens=max_num_batched_tokens,
                            decode_steps=decode_steps))
    active_steps = min(decode_steps or len(rounds), len(rounds)+output-1) if decode_batch else 0
    if decode_history+active_steps > m.context:
        raise Incompatible("background decode exceeds context")
    overlap_steps = max(0, active_steps-len(rounds))
    if topology:
        group = p.tp*p.prefill_ranks
        tp_stride, cp_stride = topology.strides(p)
        if cp:
            execution["context"].update(rank_order=topology.rank_order, tp_stride=tp_stride,
                                        cp_stride=cp_stride, per_node=topology.per_node)
        for span in (tp_stride*p.dcp, tp_stride*p.tp, cp_stride*p.cp, group, group*p.ep, group*p.ep*p.pp):
            g = topology.per_node
            if (span > g and span % g) or (span < g and p.cards > g and g % span):
                raise Incompatible("topology requires aligned TP/EP/PP groups")
    vocab = ceil(m.vocab/p.tp)
    edge = vocab*m.hidden
    counts = [m.routed(i) for i in range(m.layers)]
    kinds = m.layer_types or counts
    # Only split a repeated layer group when a specific layer is overridden.
    indices = {key.partition(".")[0] for key in overrides if "." in key}
    quiet = replace(sm, sm_preemption="off", cta_schedule=True) if sm else None
    if sm and sm.preempt_layer is not None:
        if sm.preempt_layer >= m.layers:
            raise ValueError("preempt_layer exceeds the model depth")
        indices.add(str(sm.preempt_layer))
    if custom:
        counts = [bool(z.experts) for z, _ in custom]
        kinds = [tag or bool(z.experts) for z, tag in custom]
        indices.update(map(str, range(m.layers)))
        audit = [dict(spec, weights={}, prefill={}, cache_bytes=0) for spec in _layers]
    keys = [(kind, str(i) if str(i) in indices else "") for i, kind in enumerate(kinds)]
    groups = Counter(keys)
    states, storage = {}, {}
    head_key = ("head", "")

    @lru_cache(maxsize=128)
    def price_experts(m, tokens, gate, down, step, policy_sm):
        return grouped_cost(m, p, tokens, moe, device, dtype, dict(gate_up=gate, down=down),
                            profile, factors, topology, detailed, fused_swiglu, step, policy_sm)

    cost_latent = lru_cache(maxsize=512)(latent_cost)
    cost_attention = lru_cache(maxsize=512)(attention_cost)
    cost_shards = lru_cache(maxsize=512)(sharded_ops)
    cost_context = lru_cache(maxsize=512)(context_ops)
    layer_usage = {}
    def phase(seq, decode, segment=None, lanes=None, sources=None, step=0, ep_stages=None,
              source=0, program=None, algorithm="ring" if auto else cp_algorithm):
        handoff = algorithm == "handoff"
        layer_usage.clear()
        m = model
        degree = p.prefill_ranks if handoff or shard_dense else 1
        times = Counter()
        work = Counter()
        history = segment.history if segment else 0
        background = segment.decode_batch if segment else 0
        past = segment.decode_history if segment else 0
        local_seq = seq if decode else ceil(seq/degree)
        t = (p.batch if decode else p.batch*local_seq)+background
        if lanes:
            t = sum(ceil(x.query/degree) for x in lanes)
        matrix_names = set()
        selected = []
        decoding = all(x.decode for x in lanes) if lanes else decode
        phase_sm = sm if sm and sm.preempt_phase in ("all", "decode" if decoding else "prefill") else quiet
        policy_sm = phase_sm if sm and sm.preempt_layer is None else quiet

        def add(op, count=1, hardware=None, input_bytes=None, operand_bytes=2, custom=None, info=None, exposed=1.):
            if op.tree and op.name in ("attention","mla_prefill"):
                from ..operators.tree import sparse_work
                tile = _speculation.get("tree_tile",(1,1))
                op,useful,issued=sparse_work(op,m,p,tile)
                work["tree_pairs"]+=count*useful
                work["tree_padded_pairs"]+=count*issued
                work["tree_tile_utilization"]=work["tree_pairs"]/work["tree_padded_pairs"]
                custom=info=None
            hw = hardware or (tensor if op.matrix else base)
            wop = op.work
            work["flops"] += wop.flops*count
            if op.name == "tree_attention":
                work["tree_attention_flops"] += count*wop.flops
                work["tree_attention_bytes"] += count*wop.hbm_bytes
            cost = wop.on(hw)
            us = cost.us
            traffic = wop.hbm_bytes
            grid = None
            compute_us, memory_us = cost.compute_s*1e6, cost.memory_s*1e6
            if (profile or tiled or moe or cp) and not wop.link_bytes and (
                    wop.flops or wop.hbm_bytes or wop.auxiliary_ops or wop.special):
                estimate = custom or kernel_cost(wop, hw, profile, factors,
                                                  op.shape if profile and op.matrix else (),
                                                  input_bytes, operand_bytes, policy_sm, op.name)
                if sm and info and info.get("ctas"):
                    estimate = attention_grid(op.name, estimate, info, profile, policy_sm, hw.hbm)
                grid = estimate.get("cta")
                if grid:
                    work["cta_blocks"] += count*grid["blocks"]
                    work["cta_waves"] += count*grid["waves"]
                    work["sm_preemptions"] += count*grid["preemptions"]
                    work["sm_delay_ms"] += count*grid["delay_us"]/1000
                    work["checkpoint_traffic"] += count*grid.get("checkpoint_traffic", 0)
                    work["modeled_hbm_bytes"] += count*grid.get("checkpoint_traffic", 0)
                    work["checkpoint_bytes"] = max(work["checkpoint_bytes"], grid["checkpoint_bytes"])
                us = estimate["us"]
                traffic = estimate["hbm_bytes"]+(grid.get("checkpoint_traffic", 0) if grid else 0)
                resources = estimate["resource_us"]
                compute_us = max(resources[k] for k in ("tensor", "scalar", "sfu"))
                memory_us = max(resources.get(k, 0) for k in ("l2", "smem", "hbm", "gather"))
                work["ideal_local_ms"] += count*cost.us/1000
                work["bound_"+estimate["dominant"]+"_ms"] += count*us/1000
                for level in ("hbm", "l2", "smem"):
                    work["modeled_"+level+"_bytes"] += count*estimate[level+"_bytes"]
                if op.matrix and profile:
                    work["gemm_padded_flops"] += count*estimate["padded_flops"]
                if kernel_details:
                    selected.append(dict(op=op.name, shape=op.shape, count=count,
                                         logical_flops=wop.flops, logical_hbm_bytes=wop.hbm_bytes,
                                         ideal_us=cost.us, **deepcopy(estimate)))
                    if info:
                        selected[-1]["attention"] = dict(info)
            if op.background:
                work["background_core_ms"] += count*us/1000
            if info and "history_read_bytes" in info:
                work["history_read_bytes"] += count*info["history_read_bytes"]
            elif op.name in ("attention", "mla_decode", "latent_read", "index_score"):
                length = past if op.background else (seq-1 if decode else history)
                batch = background if op.background else p.batch
                if op.span:
                    batch, size, decoding, offset = op.span
                    length = size-1 if decoding else offset
                if op.name == "attention":
                    limit = min(length, m.window-1) if m.window else length
                    dim = m.dim
                    vectors = 2*kv_heads(m, p)
                else:
                    limit = min(length, m.index_top or length) if op.name == "mla_decode" else length
                    if m.window:
                        limit = min(length, m.window-1)
                        if op.name == "mla_decode" and m.index_top:
                            limit = min(limit, m.index_top-1)
                    dim = m.index_dim if op.name == "index_score" else m.latent+m.rope
                    vectors = 1
                size = dim*WIDTH[kv_dtype]+(2*ceil(dim/kv_group_size) if kv_group_size else 0)
                work["history_read_bytes"] += count*batch*limit*vectors*size
            if wop.auxiliary_ops:
                work["auxiliary_ops"] += count*wop.auxiliary_ops
                work[op.name+".auxiliary_ops"] += count*wop.auxiliary_ops
                aux_ms = count*wop.auxiliary_ops*1000/(hw.conversion or hw.scalar)
                work["auxiliary_ms"] += aux_ms
                work[op.name+".auxiliary_ms"] += aux_ms
            for kind, amount in wop.special:
                work[op.name+"."+kind] += count*amount
            if wop.state_bytes:
                work[op.name+".state_bytes"] += count*wop.state_bytes
            work["hbm_bytes"] += wop.hbm_bytes*count
            if not wop.link_bytes:
                work["compute_ms"] += count*compute_us/1000
                work["memory_ms"] += count*memory_us/1000
                work["local_ms"] += count*us/1000
                work[op.name+".flops"] += count*wop.flops
                work[op.name+".hbm_bytes"] += count*wop.hbm_bytes
            if topology and wop.link_bytes:
                local, remote = topology.traffic(p, op.name, wop.link_bytes, count)
                work["intra_bytes"] += local
                work["inter_bytes"] += remote
                if program and count:
                    duration = exposed*1000*(local/hw.link+remote/topology.network_rate(p))/count
                    program.add(op.name, duration, traffic, local/count, remote/count, op.shape)
                times[op.name+".intra"] += exposed*1000*local/hw.link
                times[op.name+".inter"] += exposed*1000*remote/topology.network_rate(p)
            else:
                work["link_bytes"] += count*wop.link_bytes
                if program and count:
                    program.add(op.name, exposed*us/1000, traffic, wop.link_bytes, shape=op.shape, cta=grid)
                times[op.name] += exposed*count*us/1000

        def run_attention(op, count):
            if op.span:
                b, n, decoding, offset = op.span
            elif op.background:
                b, n, decoding, offset = background, past+1, True, 0
            else:
                b, n, decoding, offset = p.batch, seq, decode, history
            if cp and (not decoding or p.kv_ranks > 1):
                inputs = (m, p, b, 1 if decoding else n, n-1 if decoding else offset, decoding)
                if m.latent or m.window:
                    table = cost_shards(*inputs, attn, block, WIDTH[kv_dtype], kv_group_size, base, profile, factors)
                    operations = table.get(op.name, ())
                else:
                    operations = cost_context(*inputs, kv_width(m, kv_dtype, kv_group_size), kv_group_size, attn, block, base, profile, factors, algorithm)
                for name, kernel, stats, estimate in operations:
                    exposed = 1.
                    if name == "cp_ring_kv":
                        _, _, detail, cost = next(x for x in operations if x[0] == "attention")
                        rate = (topology.network_rate(p) if topology and cp_stride*p.prefill_ranks > topology.per_node
                                else base.link)
                        raw = 1000*kernel.link_bytes/rate
                        hidden = hidden_ms(detail["layout"]["step_pairs"], cost["us"]/1000, raw, ring_overlap)
                        exposed = (raw-hidden)/raw
                        work["ring_raw_ms"] += count*raw
                        work["ring_hidden_ms"] += count*hidden
                        work["ring_exposed_ms"] += count*(raw-hidden)
                    if stats:
                        if stats.get("splits", 1) > 1:
                            work["attention_local_partials"] += count*stats["splits"]
                        if "layout" in stats:
                            work["cp_pair_imbalance_max"] = max(work["cp_pair_imbalance_max"], stats["layout"]["imbalance"])
                        for field in ("pairs", "padded_pairs", "kv_tiles", "scalar_ops",
                                      "online_updates", "page_lookups", "page_bytes", "kv_load_bytes", "ring_steps", "index_candidates", "index_selected",
                                      "fusion_saved_rows", "fusion_ops", "kv_loaded_rows", "sort_items",
                                      "sort_ops", "sort_bytes", "gather_segments", "gather_latency_us",
                                      "gather_hbm_extra", "gather_l2_extra", "gather_metadata_bytes", "fusion_mask_ops",
                                      "union_bytes", "fusion_smem_bytes", "fusion_barriers", "fusion_stall_us"):
                            work["attention_"+field] += count*stats.get(field, 0)
                        work["kv_scale_bytes"] += count*stats.get("kv_scale_bytes", 0)
                        work["attention_workspace_bytes"] = max(work["attention_workspace_bytes"],
                                                                stats.get("workspace_bytes", 0))
                    if kernel.link_bytes:
                        work[name+"_bytes"] += count*kernel.link_bytes
                    shape = op.shape
                    if decoding and stats and attn.backend == "split_kv" and "splits" in stats:
                        shape = (stats["splits"],)
                    add(replace(op, name=name, shape=shape, work=kernel), count,
                        custom=estimate, info=stats, exposed=exposed)
                return
            if op.tree and not m.latent:
                add(op,count)
                return
            if m.latent:
                kernels = cost_latent(m, b, 1 if decoding else n, n-1 if decoding else offset,
                                      m.heads//p.tp, base, config=attn, decode=decoding,
                                      block=block, kv_width=WIDTH[kv_dtype], kv_group_size=kv_group_size,
                                      profile=profile, scenario=factors)
                names = [op.name]
                if op.name == "index_topk" and "index_sort" in kernels:
                    names.append("index_sort")
                if op.name == "mla_prefill" and "dsa_union" in kernels:
                    names.insert(0, "dsa_union")
                if op.name == "mla_decode" and "split_kv_reduce" in kernels:
                    names.append("split_kv_reduce")
                for name in names:
                    kernel, estimate, stats = kernels[name]
                    for metric in ("pairs", "padded_pairs", "kv_tiles", "online_updates", "scalar_ops",
                                   "page_lookups", "page_bytes", "kv_load_bytes", "index_candidates",
                                   "fusion_saved_rows", "fusion_ops", "kv_loaded_rows", "sort_items",
                                   "sort_ops", "sort_bytes", "gather_segments", "gather_latency_us",
                                   "gather_hbm_extra", "gather_l2_extra", "gather_metadata_bytes", "fusion_mask_ops", "union_bytes",
                                   "fusion_smem_bytes", "fusion_barriers", "fusion_stall_us",
                                   "index_selected", "index_score_bytes", "index_comparisons", "index_id_bytes"):
                        if metric in stats:
                            work["attention_"+metric] += count*stats[metric]
                    work["kv_scale_bytes"] += count*stats.get("kv_scale_bytes", 0)
                    work["attention_workspace_bytes"] = max(work["attention_workspace_bytes"],
                                                            stats.get("workspace_bytes", 0))
                    add(replace(op, name=name, work=kernel), count, custom=estimate, info=stats)
                return
            result = cost_attention(b, 1 if decoding else n, n-1 if decoding else offset,
                                    m.heads//p.tp, kv_heads(m, p), m.dim, base,
                                    config=attn, decode=decoding, block=block, window=m.window,
                                    kv_width=WIDTH[kv_dtype], kv_group_size=kv_group_size,
                                    profile=profile, scenario=factors)
            stats = result.stats
            for name in ("pairs", "padded_pairs", "kv_tiles", "online_updates", "scalar_ops",
                         "page_lookups", "page_bytes", "kv_load_bytes"):
                work["attention_"+name] += count*stats[name]
            work["kv_scale_bytes"] += count*stats["kv_scale_bytes"]
            work["attention_workspace_bytes"] = max(work["attention_workspace_bytes"],
                                                     stats["workspace_bytes"])
            add(replace(op, work=result.core), count, custom=result.estimate, info=stats)
            if stats["workspace_bytes"]:
                add(replace(op, name="split_kv_reduce", work=result.reduction), count,
                    custom=result.reduce_estimate)

        def run_experts(index, count, resident):
            policies = {}
            for name in ("gate_up", "down"):
                q = default
                for alias in (name, "expert_"+name):
                    for candidate in ([alias, f"{index}.{alias}"] if index else [alias]):
                        if candidate in overrides:
                            used.add(candidate)
                            q = overrides[candidate]
                policies[name] = q
            stages, weights, scratch, workspace = price_experts(
                m, sources or t, policies["gate_up"], policies["down"],
                step if moe.hot_schedule or moe.hot_stride else 0, policy_sm)
            if sources is not None:
                workspace = stages[0][0]["rank_workspace"][source]
                scratch = max(stage["rank_scratch"][source] for stage, _ in stages)
            if ep_stages is not None:
                ep_stages.extend(dict(stage, layers=count) for stage, _ in stages)
            if custom and not lanes:
                entry = audit[int(index)]
                entry["expert_workspace_bytes"] = max(entry.get("expert_workspace_bytes", 0), workspace)
                if not decode:
                    entry.setdefault("expert_chunks", []).append({
                        "assignments": t*p.ep*m.top,
                        "rank_rows": [sum(stage["rank_rows"][i] for stage, _ in stages) for i in range(p.ep)],
                        "workspace_bytes": workspace,
                        "exposed_ms": sum(stage["exposed_dispatch_us"]+stage["exposed_combine_us"]
                                          for stage, _ in stages)/1000})
            local = m.experts//p.ep
            resident["parameters"] += local*3*m.hidden*(m.expert_dim//p.tp)
            fields = ("payload", "scales", "zeros")
            for parts in weights.values():
                for field, size in zip(fields, parts):
                    resident[field] += local*size
            work["moe_workspace_bytes"] = max(work["moe_workspace_bytes"], workspace)
            work["moe_assignments"] += (sum(sources) if sources else t*p.ep)*m.top*count
            work["moe_resident_weight_bytes"] += local*sum(map(sum, weights.values()))*count
            for stage, ops in stages:
                sent = stage["tokens"]*m.top
                rank = stage["critical_rank"]
                work["moe_max_imbalance"] = max(work["moe_max_imbalance"], stage["imbalance"])
                work["moe_max_expert_imbalance"] = max(work["moe_max_expert_imbalance"], stage["expert_imbalance"])
                work["moe_peak_expert_rows"] = max(work["moe_peak_expert_rows"], max(map(max, stage["rows"])))
                work["moe_remote_assignments"] += count*(sum(stage["rank_rows"])-sum(
                    row[i] for i, row in enumerate(stage["flow"])))
                work["moe_critical_rows"] += count*stage["rank_rows"][rank]
                work["moe_active_expert_calls"] += count*stage["active"][rank]
                work["moe_weight_bytes"] += count*stage["rank_weight_bytes"][rank]
                work["moe_group_weight_bytes"] += count*sum(stage["rank_weight_bytes"])
                work["moe_expert_ms"] += count*stage["compute_us"]/1000
                if p.ep > 1:
                    add(Op("dispatch_pack", Work(sent, sent*(4*m.hidden+16), scalar=True)), count)
                for name, size in (("dispatch", 2*m.hidden+8), ("combine", 2*m.hidden)):
                    raw = count*stage[name+"_us"]/1000
                    exposed = count*stage["exposed_"+name+"_us"]/1000
                    work["moe_"+name+"_ms"] += raw
                    work["moe_hidden_ms"] += raw-exposed
                    work["moe_exposed_ms"] += exposed
                    intra = count*stage["intra_rows"]*size
                    inter = count*stage["inter_rows"]*size
                    work["moe_"+name+"_bytes"] += intra+inter
                    work["moe_"+name+"_intra_bytes"] += intra
                    work["moe_"+name+"_inter_bytes"] += inter
                    if topology:
                        work["intra_bytes"] += intra
                        work["inter_bytes"] += inter
                    else:
                        work["link_bytes"] += intra
                    times[name] += exposed
                    if program:
                        if name == "dispatch":
                            program.add(name, exposed/count, 0, intra/count, inter/count)
                        else:
                            combine = (name, exposed/count, 0, intra/count, inter/count)
                for op, hw, price in ops:
                    if op.matrix:
                        matrix_names.add(op.name)
                        name = op.name.removeprefix("expert_")
                        rows, k, n, _, active = op.shape
                        for field, size in zip(fields, weights[name]):
                            work["matrix_"+field+"_bytes"] += count*active*size
                            work[op.name+"."+field+"_bytes"] += count*active*size
                            work["matrix_bytes"] += count*active*size
                        q = policies[name]
                        if q and q.mode != "bandwidth":
                            if q.native:
                                data, scale = q.activation_storage(rows, k)
                                work["activation_scale_bytes"] += count*scale
                                if q.mode == "separate":
                                    work["activation_roundtrip_bytes"] += 2*count*(data+scale)
                            elif q.mode == "separate" and q.weight not in ("bf16", "fp16"):
                                work["weight_roundtrip_bytes"] += 4*k*n*active*count
                        for level in ("hbm", "l2"):
                            work["moe_operand_b_"+level+"_bytes"] += count*price["operand_b_"+level+"_bytes"]
                        work["moe_logical_flops"] += op.work.flops*count
                        work["moe_padded_flops"] += price.get("padded_flops", op.work.flops)*count
                    add(op, count, hw, custom=price)
                    if kernel_details and op.name == "expert_gate_up":
                        selected[-1]["moe"] = stage
                if program:
                    program.add(*combine)
                if p.ep > 1:
                    add(Op("combine_unpack", Work(sent, sent*(4*m.hidden+4), scalar=True)), count)
            return scratch

        def run_chain(op, count):
            # Token-wise GEMMs run on each shard. Conv and delta dependencies
            # serialize the active intervals and preserve one final state per rank.
            b, rows, _, offset = op.span or (p.batch, seq, False, history)
            ranks = min(rows, degree)
            g, h = m.key_heads//p.tp, m.value_heads//p.tp
            k, v = m.key_dim, m.value_dim
            for i in range(ranks):
                length = rows//ranks+int(i < rows % ranks)
                initial = bool(i or offset)
                if op.name == "conv1d":
                    part = causal_conv1d(b, length, 2*g*k+h*v, m.conv_kernel)
                    if initial:
                        part = replace(part, hbm_bytes=part.hbm_bytes+part.state_bytes)
                else:
                    part = chunk_gated_delta_rule(b, length, h, k, v, chunk, key_heads=g, initial=initial)
                add(replace(op, work=replace(part, state_bytes=part.state_bytes if i == 0 else 0)), count)
                if i:
                    work["state_read_bytes"] += count*part.state_bytes
                if i+1 < ranks:
                    add(Op("gdn_handoff", Work(link_bytes=part.state_bytes)), count)
                    work["gdn_handoff_bytes"] += count*part.state_bytes
            hops = ceil(log2(degree))
            add(Op("gdn_broadcast", Work(link_bytes=hops*part.state_bytes)), count)
            work["gdn_broadcast_bytes"] += count*hops*part.state_bytes

        def run(key, ops, count):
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
                    op = replace(op, work=Work(t*m.hidden*(2*m.top-1),
                                               2*t*((m.top+1)*m.hidden+m.top), scalar=True))
                if handoff and op.name in ("conv1d", "delta_chunk") and not (
                        op.span[2] if op.span else decode or op.background):
                    if op.weights:
                        resident["parameters"] += op.weights
                        resident["payload"] += op.weights*w
                    run_chain(op, count)
                    continue
                context_kernel = cp and (p.kv_ranks > 1 or not (
                    op.span[2] if op.span else decode or op.background))
                if position_shards and op.name == "latent_read":
                    run_attention(op, count)
                    continue
                if (tiled or context_kernel) and op.name in ("attention", "mla_decode", "mla_prefill", "index_score", "index_topk"):
                    run_attention(op, count)
                    continue
                if not op.background:
                    resident["parameters"] += op.weights
                if op.matrix:
                    matrix_names.add(op.name)
                q = default
                if op.matrix:
                    name = "kv_up" if op.name in ("absorb_q", "expand_v") else op.name
                    for name in ([name, f"{index}.{name}"] if index else [name]):
                        if name in overrides:
                            used.add(name)
                            q = overrides[name]
                if not op.matrix or q is None:
                    if not op.background:
                        resident["payload"] += op.weights*w
                    if op.matrix:
                        _, k, n, _, active = op.shape
                        work["matrix_bytes"] += k*n*active*w*count
                    if kv_group_size and kind != "linear_attention":
                        before = op.work.hbm_bytes
                        if op.span:
                            b, n, decoding, offset = op.span
                            op = cache_conversion(op, shape, replace(p, batch=b), n, decoding, kv_group_size, offset)
                        elif op.background:
                            op = cache_conversion(op, m, replace(p, batch=background),
                                                  past+1, True, kv_group_size)
                        else:
                            op = cache_conversion(op, shape, p, seq, decode, kv_group_size, history)
                        work["kv_scale_bytes"] += count*(op.work.hbm_bytes-before)
                    add(op, count, operand_bytes=1 if dtype == "fp8" else 2)
                    continue
                rows, k, n, copies, active = op.shape
                cost = cost_for(rows, k, n, q, active)
                if q.native and q.mode != "bandwidth":
                    a_data, a_scale = q.activation_storage(rows, k)
                    work["activation_scale_bytes"] += a_scale*count
                    if q.mode == "separate":
                        work["activation_roundtrip_bytes"] += 2*(a_data+a_scale)*count
                elif cost.scratch:
                    work["weight_roundtrip_bytes"] += 4*k*n*active*count
                for field_name in ("payload", "scales", "zeros"):
                    size = getattr(cost, field_name)
                    if not op.background:
                        resident[field_name] += size*copies
                    work["matrix_"+field_name+"_bytes"] += size*active*count
                    work["matrix_bytes"] += size*active*count
                    work[op.name+"."+field_name+"_bytes"] += size*active*count
                if cost.conversion.hbm_bytes:
                    suffix = ".quantize" if q.native else ".dequantize"
                    add(Op(op.name+suffix, cost.conversion), count)
                scratch = max(scratch, cost.scratch)
                packed_input = q.native and q.mode == "separate"
                add(replace(op, work=cost.gemm), count, compute_hw(cost.compute),
                    cost.scratch if packed_input else None, WIDTH[q.activation] if q.native else 2)
            if custom and lanes:
                layer_usage[key] = (scratch, work["attention_workspace_bytes"], work["moe_workspace_bytes"])
            if lanes:
                work["conversion_scratch"] = max(work["conversion_scratch"], scratch)
                return
            if custom and pooled:
                layer_usage[key] = (scratch, work["attention_workspace_bytes"], work["moe_workspace_bytes"])
            if key not in storage:
                resident["scratch"] = scratch
                storage[key] = resident
            elif not decode or shape.latent or background or moe:
                # MLA partitions kv_up differently in its two phases.
                for field_name in ("payload", "scales", "zeros"):
                    storage[key][field_name] = max(storage[key][field_name], resident[field_name])
                storage[key]["scratch"] = max(storage[key]["scratch"], scratch)

        for op in vocab_parallel_embedding(t, m.hidden, m.vocab, p.tp, w, detailed=detailed):
            add(op)
        if detailed:
            add(Op("input_norm", rmsnorm(t, m.hidden)))
        for key, count in groups.items():
            policy_sm = phase_sm if sm and (sm.preempt_layer is None or key[1] == str(sm.preempt_layer)) else quiet
            if program:
                program.key = key
            if lanes:
                m = custom[int(key[1])][0] if custom else model
                if custom:
                    old_attention = work.pop("attention_workspace_bytes", 0)
                    old_experts = work.pop("moe_workspace_bytes", 0)
                ops = list(packed_layer(m, p, key[0], lanes, w, WIDTH[kv_dtype], routing,
                                        chunk=chunk, detailed=detailed, fused=fused_swiglu, local_tokens=t))
                work["state_read_bytes"] += count*sum(
                    op.work.state_bytes for op in ops if op.span and (op.span[2] or op.span[3]))
                run(key, ordered(ops) if program else ops, count)
                if custom:
                    work["attention_workspace_bytes"] = max(old_attention, work["attention_workspace_bytes"])
                    work["moe_workspace_bytes"] = max(old_experts, work["moe_workspace_bytes"])
                continue
            shape = custom[int(key[1])][0] if custom else model
            m = shape
            ops = list(layer(shape, p, key[0], local_seq, decode, w, WIDTH[kv_dtype], routing, chunk=chunk,
                             detailed=detailed, fused=fused_swiglu, history=history,
                             background=background, past=past))
            if not decode:
                states[key[0]] = max(states.get(key[0], 0), sum(op.work.state_bytes for op in ops))
            if not decode and key[0] == "linear_attention":
                work["state_read_bytes"] += count*sum(
                    op.work.state_bytes for op in ops if op.background or history)
            if custom and not decode:
                entry = audit[int(key[1])]
                weights = Counter()
                for op in ops:
                    if not op.background:
                        weights[op.name] += op.weights
                entry.update(weights=dict(weights), state_bytes=max(entry.get("state_bytes", 0),
                             sum(op.work.state_bytes for op in ops)))
                if decode_batch:
                    entry.setdefault("mixed_chunks", []).append(dict(foreground_rows=p.batch*local_seq,
                           background_rows=background, background_history=past if background else None))
                before = times.copy()
            if custom:
                old_attention = work.pop("attention_workspace_bytes", 0)
                old_experts = work.pop("moe_workspace_bytes", 0)
            run(key, ops, count)
            if custom:
                item = audit[int(key[1])]
                item["attention_workspace_bytes"] = max(item.get("attention_workspace_bytes", 0),
                                                         work["attention_workspace_bytes"])
                work["attention_workspace_bytes"] = max(old_attention, work["attention_workspace_bytes"])
                work["moe_workspace_bytes"] = max(old_experts, work["moe_workspace_bytes"])
            if custom and not decode:
                entry["prefill"] = dict(Counter(entry["prefill"]) + (times-before))
        m = model
        policy_sm = phase_sm if sm and sm.preempt_layer is None else quiet
        if program:
            program.key = "pipeline"
        add(Op("pipeline", p2p(2*t*m.hidden)), p.pp-1)
        rows = p.batch+background if decode else segment.logits_rows
        if rows:
            if program:
                program.key = "head"
            run(head_key, lm_head(rows, m.hidden, m.vocab, p.tp, w, gather=gather_logits), 1)
        work["linear_ms"] = sum(times[name] for name in matrix_names)
        return times, work, selected

    seen_graphs = set()
    static_pools = []

    def submit_static(program, times, batch, segment, work, weight=1):
        path = program.expand(keys, p.pp)
        key = signature(path, batch) if cuda.cuda_graph else None
        info = submission(cuda, len(path), key not in seen_graphs, batch[0] == "decode", weight)
        seen_graphs.add(key)
        if pooled:
            static_pools.append((key if info["mode"] == "graph" else None, segment, batch[0] == "decode",
                                 work["attention_workspace_bytes"], work["moe_workspace_bytes"], work["checkpoint_bytes"],
                                 layer_usage.copy()))
        times["cuda_submit"] += info["overhead_ms"]
        if cuda.kernel_trace:
            info["program"] = [dict(stage=k, layer=i, op=op.name, isolated_ms=op.ms,
                                    stream="comm" if op.local or op.remote else "compute",
                                    **({"cta": op.cta} if op.cta else {}))
                               for k, i, op in path]
        execution["submissions"].append(dict(**info, batch=batch, weight=weight))

    pre, pre_work = Counter(), Counter()
    reports = []
    for i, segment in enumerate(rounds, 1):
        program = Program() if cuda and requests is None else None
        times, work, selected = phase(segment.query, False, segment, program=program)
        if program:
            submit_static(program, times, ("prefill", segment.query, segment.decode_batch, segment.logits_rows), segment, work)
        if importer and requests is None and i == 1:
            event = importer()
            execution["reshard"] = event
            times["kv_reshard"] = event["ms"]
            work["kv_reshard_bytes"] = event["bytes"]
            work["local_ms"] += event["read_ms"]+event["write_ms"]
        pre.update(times)
        for name, value in work.items():
            if name.endswith(".state_bytes") or name in ("cp_pair_imbalance_max", "checkpoint_bytes", "attention_workspace_bytes", "moe_workspace_bytes", "moe_max_imbalance", "moe_peak_expert_rows", "moe_max_expert_imbalance"):
                pre_work[name] = max(pre_work[name], value)
            else:
                pre_work[name] += value
        reports.append(dict(index=i, **vars(segment),
                            history_read_bytes=work["history_read_bytes"],
                            background_core_ms=work["background_core_ms"],
                            tokens=p.batch*segment.query+segment.decode_batch,
                            ms=sum(times.values()), linear_ms=work["linear_ms"],
                            attention_ms=sum(times[n] for n in ("attention", "mla_prefill", "mla_decode", "split_kv_reduce", "cp_softmax_merge", "dsa_union")),
                            **({"index_ms": times["index_score"]+times["index_topk"]+times["index_sort"]} if tiled and m.index_top else {}),
                            delta_ms=times["delta_chunk"]+times["delta_step"],
                            matrix_bytes=work["matrix_bytes"], hbm_bytes=work["hbm_bytes"],
                            state_read_bytes=work["state_read_bytes"],
                            communication_ms=max(0, sum(times.values())-work["local_ms"]-times["cuda_submit"]) if p.cards > 1 or importer else 0,
                            flops=work["flops"], ops_ms=dict(times),
                            **({"moe": {k: v for k, v in work.items() if k.startswith("moe_")}} if moe else {}),
                            **({"attention": {k: v for k, v in work.items() if k.startswith("attention_")}}
                               if tiled or cp else {}),
                            **({"kernels": selected} if selected else {})))
    if unused := overrides.keys()-used:
        raise ValueError(f"unknown linear overrides: {sorted(unused)}")
    moe_workspace = pre_work["moe_workspace_bytes"]
    if output > 1 and (moe or (m.latent or custom) and (default or overrides) or overlap_steps):
        _, probe, _ = phase(prompt+1, True, Round(0, 1, decode_batch if overlap_steps else 0,
                                                 decode_history+len(rounds), 0))
        moe_workspace = max(moe_workspace, probe["moe_workspace_bytes"])
        if moe and 0 < overlap_steps < output-1:
            moe_workspace = max(moe_workspace, phase(prompt+1, True)[1]["moe_workspace_bytes"])
    def layer_memory(j, last, scratch, segments, att_bytes, expert_bytes, decoding=False):
        z, tag = custom[j]
        return memory(z, p, prompt, output, 0, kv_width(z, kv_dtype, kv_group_size),
                      reserve, 1, int(bool(z.experts)), scratch, block, prefix,
                      segments, int(tag == "linear_attention"), audit[j]["state_bytes"],
                      logits, gather_logits, last, chunk, decode_history+active_steps, attention_config=attn, custom_tag=tag,
                      handoff=handoff, dense_split=shard_dense, decoding=decoding,
                      moe_workspace=expert_bytes, attention_workspace=att_bytes)

    stages, metadata, params, layout = [], [], [], []
    start = 0
    head_q = overrides.get("lm_head", default)
    tied_copy = m.tied and p.pp == 1 and (head_q is None or head_q.weight in ("bf16", "fp16"))
    for i in range(p.pp):
        depth = m.layers//p.pp + int(i < m.layers % p.pp)
        routed = sum(counts[start:start+depth])
        gdn_count = m.layer_types[start:start+depth].count("linear_attention")
        last = i == p.pp-1
        if custom:
            gdn_count = sum(tag == "linear_attention" for _, tag in custom[start:start+depth])
        entries = [storage[key] for key in keys[start:start+depth]]
        start += depth
        if last and not tied_copy:
            entries.append(storage[head_key])
        extra = (edge if i == 0 else 0) + (m.hidden if last else 0)
        summary = Counter(parameters=extra, payload=extra*w)
        for entry in entries:
            summary.update(entry)
        params.append(summary.pop("parameters"))
        summary["scratch"] = max(entry["scratch"] for entry in entries)
        metadata.append(dict(summary))
        weight_bytes = summary["payload"]+summary["scales"]+summary["zeros"]
        if last and _speculation is not None and "draft_pool" not in _speculation:
            weight_bytes += (_speculation["draft"].memory if "draft" in _speculation else
                             2*m.hidden*ceil(m.vocab/p.tp)*_speculation.get("heads", 1))
        layout.append((weight_bytes, depth, routed, gdn_count, last))
        stages.append(memory(m, p, prompt, output, weight_bytes, kv, reserve, depth, routed,
                             summary["scratch"], block, prefix, rounds, gdn_count,
                             states.get("linear_attention", 0), logits, gather_logits, last, chunk,
                             decode_history+active_steps, attention_config=attn, handoff=handoff,
                             attention_workspace=pre_work["attention_workspace_bytes"], moe_workspace=moe_workspace))
        if custom:
            cache = activation = table = 0
            for j in range(start-depth, start):
                z, tag = custom[j]
                mem = layer_memory(j, last, summary["scratch"], rounds, audit[j]["attention_workspace_bytes"],
                                   audit[j].get("expert_workspace_bytes", 0))
                if attn.paged and tag != "linear_attention":
                    entries = p.batch*ceil(min(prompt+output-1, z.window or z.context)/(block*p.kv_ranks))
                    entries += decode_batch*ceil(min(decode_history+active_steps, z.window or z.context)/(block*p.kv_ranks))
                    size = entries*attn.page_bytes
                    mem = replace(mem, cache=mem.cache-min(size, table))
                    table = max(table, size)
                cache += mem.cache
                activation = max(activation, mem.activation)
                audit[j].update(stage=i, cache_bytes=mem.cache, storage=dict(storage[keys[j]]),
                                kv_ranks=1 if tag == "linear_attention" else p.kv_ranks,
                                dense_ranks=p.prefill_ranks if handoff or shard_dense else 1)
            stages[-1] = replace(stages[-1], cache=cache, activation=activation)
    def checkpoint_at(index, size):
        if not size or sm.preempt_layer is None:
            return size
        start = sum(x[1] for x in layout[:index])
        return size if start <= sm.preempt_layer < start+layout[index][1] else 0

    if requests is not None:
        pools = ([GraphPool(cuda, p.pp, p.ep, resources.capacity) for _ in range(p.dp)] if pooled else None)

        def evaluate_rank(rank, lanes, pages, paused, sources, step, stages, algorithm):
            t = sources[rank]
            segment = Round(0, t, 0, 0, sum(x.emit for x in lanes))
            program = Program() if cuda or _microbatch or requests is KERNEL_ENGINE else None
            if lanes:
                times, work, selected = phase(t, False, segment, lanes, sources, step,
                                              stages if not stages else None, rank, program, algorithm)
            else:
                # No local attention. This rank can still receive remote rows
                # and retain KV for paused streams.
                times, selected = {}, []
                work = Counter(conversion_scratch=max(s["rank_scratch"][rank] for s in stages),
                               moe_workspace_bytes=max(s["rank_workspace"][rank] for s in stages
                                                       if "rank_workspace" in s))
            local = [memory(m, p, t, 0, weights, kv, reserve, depth, routed,
                            work["conversion_scratch"], block, 0, [segment], gdn_count,
                            states.get("linear_attention", 0), 1, gather_logits, last, chunk,
                            lanes=lanes, reserved_pages=pages, paused=paused, attention_config=attn, handoff=algorithm == "handoff",
                            attention_workspace=work["attention_workspace_bytes"], moe_workspace=work["moe_workspace_bytes"])
                     for weights, depth, routed, gdn_count, last in layout]
            if custom:
                offset = 0
                for i, (_, depth, _, _, last) in enumerate(layout):
                    cache = activation = 0
                    table = False
                    for j in range(offset, offset+depth):
                        z, tag = custom[j]
                        scratch, att, experts = (layer_usage[keys[j]] if lanes else
                                                (work["conversion_scratch"], 0, work["moe_workspace_bytes"]))
                        if lanes and j == m.layers-1:
                            scratch = max(scratch, layer_usage.get(head_key, (0,))[0])
                        mem = memory(z, p, t, 0, 0, kv_width(z, kv_dtype, kv_group_size), reserve,
                                     1, int(bool(z.experts)), scratch, block, 0, [segment],
                                     int(tag == "linear_attention"), audit[j]["state_bytes"], 1,
                                     gather_logits, j == m.layers-1, chunk, lanes=lanes, reserved_pages=pages,
                                     paused=paused, attention_config=attn, handoff=algorithm=="handoff",
                                     attention_workspace=att, moe_workspace=experts, custom_tag=tag,
                                     dense_split=shard_dense)
                        cache += mem.cache
                        if attn.paged and tag!="linear_attention":
                            if table:
                                cache -= pages*attn.page_bytes
                            table = True
                        activation = max(activation, mem.activation)
                    local[i] = replace(local[i], cache=cache, activation=activation)
                    offset += depth
            if work["checkpoint_bytes"]:
                local = [replace(x, checkpoint=checkpoint_at(i, work["checkpoint_bytes"])) for i, x in enumerate(local)]
            peak = max(local, key=lambda x: x.total)
            if peak.total > resources.capacity:
                return None
            return dict(ms=sum(times.values()), tokens=t, logits_rows=segment.logits_rows,
                        peak_bytes=peak.total, peak_stage=vars(peak), ops_ms=dict(times),
                        **({"_program": program.expand(keys, p.pp)} if program else {}),
                        **({"_stage_memory": local} if pooled else {}),
                        **({"kernels": selected} if selected else {}),
                        work={k: v for k, v in work.items() if "." not in k})

        def evaluate(parts, step):
            if not auto:
                return fixed_round(parts, step, cp_algorithm)
            if all(x.decode for lanes, _, _ in parts for x in lanes):
                return {"_layouts": {"decode": fixed_round(parts, step, "ring")}}
            choices = ["ring", "contiguous", "zigzag"]
            if not ring_overlap and not ((m.heads//p.tp) % p.prefill_ranks or kv_heads(m, p) % p.prefill_ranks):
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
            for rank in sorted(range(p.ep), key=lambda i: not sources[i]):
                lanes, pages, paused = parts[rank]
                cost = evaluate_rank(rank, lanes, pages, paused, sources, step, stages, algorithm)
                if cost is None:
                    return None
                if _round_graph is not None and lanes:
                    from ..extensions.graph import price_round_graph
                    price_round_graph(cost, lanes, _round_graph)
                costs[rank] = cost
            critical = max(costs, key=lambda i: costs[i]["ms"])
            result = dict(costs[critical])
            if pooled:
                result["_stage_memory"] = [x for i in range(p.ep) for x in costs[i]["_stage_memory"]]
            if serving.contention != "none" and serving.dp_migration != "off":
                result["rank_traffic"] = [
                    (w.get("hbm_bytes", 0)+w.get("checkpoint_traffic", 0), w.get("intra_bytes", 0)+w.get("link_bytes", 0),
                     w.get("inter_bytes", 0)) for w in (costs[i]["work"] for i in range(p.ep))]
            if moe:
                peak_rank = max(costs, key=lambda i: costs[i]["peak_bytes"])
                peak = costs[peak_rank]
                fraction, offset = moe.hotspot(step, max(z.experts for z in shapes))
                received = [sum(g["rank_rows"][i]*g["layers"] for g in stages) for i in range(p.ep)]
                result.update(tokens=sum(sources), logits_rows=sum(c["logits_rows"] for c in costs.values()),
                              peak_bytes=peak["peak_bytes"], peak_stage=peak["peak_stage"],
                              ep=dict(step=step, source_tokens=sources, critical_source=critical,
                                      source_ms=[costs[i]["ms"] for i in range(p.ep)], peak_rank=peak_rank,
                                      rank_peak_bytes=[costs[i]["peak_bytes"] for i in range(p.ep)],
                                      rank_workspace=[costs[i]["work"]["moe_workspace_bytes"] for i in range(p.ep)],
                                      rank_assignments=received, imbalance=max(received)*p.ep/sum(received),
                                      hot_fraction=fraction, hot_offset=offset, stages=stages))
            if _microbatch:
                from ..extensions.pipeline import round_pipeline
                rows = []
                for cost in costs.values():
                    row = [0.] * p.pp
                    for stage, _, op in cost["_program"]:
                        row[stage] += op.ms
                    rows.append(row)
                if _streaming and serving.contention != "none":
                    traffic = []
                    for rank in range(p.ep):
                        per_stage = [[0., 0., 0.] for _ in range(p.pp)]
                        for stage, _, kernel in costs[rank]["_program"]:
                            for i, volume in enumerate((kernel.hbm, kernel.local, kernel.remote)):
                                per_stage[stage][i] += volume
                        traffic.append(per_stage)
                    result["_stage_traffic"] = traffic
                    if serving.dma_policy == "kernel":
                        result["_rank_programs"] = [costs[i]["_program"] for i in range(p.ep)]
                result["_profile"] = list(map(max, zip(*rows)))
                if split and not _streaming:
                    return round_pipeline(result, parts, _microbatch, cuda,
                                          lambda group: fixed_round(group, step, algorithm, False))
            return result

        if requests is ROUND_ENGINE or requests is KERNEL_ENGINE:
            return fixed_round

        def transfer(job, dst, queue, replica=None):
            # Direct page-to-page DMA. Source pages stay live until the barrier.
            def rows(n):
                return min(n, m.window or n)

            valid = rows(job.context)
            # Each logical page spans one physical page per KV owner.
            span = block*p.kv_ranks
            pages = ceil(valid/span)
            lanes = p.tp*p.prefill_ranks
            copies = lanes//p.kv_ranks
            first = job.context-valid
            shard_rows = [len(range(first+(r-first) % p.kv_ranks, job.context, p.kv_ranks))
                          for r in range(p.kv_ranks)]
            critical_rows = max(shard_rows)
            stage_totals = []
            resident = [j for j in queue if j.context]+[job]
            required = sum(ceil(rows(j.planned_context if preemption == "none" and serving.kv_lookahead is None and _speculation is None else j.context)/span)
                           for j in resident)
            if max_cache_pages is not None and required > max_cache_pages:
                return None
            width = kv_row_width(m, p)
            entry = attn.page_bytes if attn.paged else 0
            payload = recurrent = tables = 0
            stage_bytes = []
            peaks = []
            replica = job.replica if replica is None else replica
            for weights, depth, _, gdn, _ in layout:
                state = gdn*states.get("linear_attention", 0)
                stride = (depth-gdn)*width*kv
                if custom:
                    subset = [(z,tag,item) for (z,tag),item in zip(custom,audit) if item["stage"]==len(peaks)]
                    state = sum(item["state_bytes"] for _,tag,item in subset if tag=="linear_attention")
                    stride = sum(kv_row_width(z,p)*kv_width(z,kv_dtype,kv_group_size)
                                 for z,tag,_ in subset if tag!="linear_attention")
                table = entry if depth > gdn else 0
                tables += table
                recurrent += state
                payload += critical_rows*stride+state
                stage_bytes.append((critical_rows*stride+state, pages*table))
                stage_totals.append(valid*stride*copies+state*lanes)
                cache = required*(block*stride+table)+len(resident)*state
                pool = pools[replica].reserved[dst*p.pp+len(peaks)] if pooled else 0
                peaks.append(Memory(weights, cache, 0, reserve*GIB, graph_pool=pool))
            peak = max(peaks, key=lambda x: x.total)
            if peak.total > resources.capacity:
                return None
            # The destination preserves TP/CP/PCP ownership. DCP reuses TP.
            src_gpu = (job.replica*p.pp*p.ep+job.source)*lanes
            dst_gpu = (replica*p.pp*p.ep+dst)*lanes
            remote = bool(topology and src_gpu//topology.per_node != dst_gpu//topology.per_node)
            rate = topology.network_rate(p) if remote else base.link
            link_ms = 1000*payload/rate
            hbm_ms = 1000*(2*payload+pages*tables)/base.hbm
            return dict(rows=valid, pages=pages, bytes=sum(stage_totals), inter_node=remote,
                        shard_rows=shard_rows, physical_lanes=lanes, kv_copies=copies,
                        stage_total_bytes=stage_totals, critical_bytes=payload,
                        stage_bytes=stage_bytes, rate_Bps=rate, startup_ms=serving.startup_us/1000,
                        state_bytes=recurrent*lanes, kv_bytes=sum(stage_totals)-recurrent*lanes,
                        destination_pages=required, destination_peak_bytes=peak.total,
                        pinned_pages=ceil(rows(job.planned_context)/span) if preemption == "none" else pages,
                        destination_stage=vars(peak), link_ms=link_ms, hbm_ms=hbm_ms,
                        ms=serving.startup_us/1000+link_ms+hbm_ms)

        def import_cost(parts, replica):
            routes = []
            for j, (lanes, _, _) in enumerate(parts):
                count = sum(l.history == initial_cache and not l.decode for l in lanes)
                if count:
                    dst = replica*p.ep+j
                    routes.append((dst % (kv_source.dp*kv_source.ep), dst, count))
            return importer(tuple(routes)) if routes else None

        result = simulate(requests, stream_plan, m, evaluate, budget=budget, chunk=stream_chunk,
                          background=background_cohort, speculation=_speculation, streaming=_microbatch if _streaming else None, policy=scheduling_policy, preemption=preemption, max_pages=max_cache_pages,
                          block=block*p.kv_ranks, target=target_tpot_ms, ttft=target_ttft_ms, closed_loop=closed_loop,
                          serving=serving, transfer=transfer, fabric=Fabric(p, base, topology), cuda=cuda, pools=pools,
                          import_cost=import_cost if importer else None, cached=initial_cache,
                          ep_policy=ep_policy, auto_cp=auto, cp_chunks=cp_chunk_sizes, dynamic=bool(moe and (moe.hot_schedule or moe.hot_stride)))
        if custom:
            result.metrics["architecture"] = dict(layers=[dict(spec, stage=item["stage"], storage=item["storage"])
                                                         for spec,item in zip(_layers,audit)],
                                                   stage_parameters=params, stage_storage=metadata)
        return replace(result, execution=execution)
    # Decode positions are prompt+1 ... prompt+output-1.
    intervals = []
    dec, dec_work = Counter(), Counter()
    for offset, length, bg in ((0, overlap_steps, decode_batch),
                               (overlap_steps, output-1-overlap_steps, 0)):
        if not length:
            continue
        # Sample the midpoint of each constant-batch interval independently.
        start = offset+1
        mid = start+(length-1)//2
        steps = range(start, start+length) if exact_decode else range(mid, mid+2-length%2)
        for step in steps:
            segment = Round(0, 1, bg, decode_history+len(rounds)+step-1, 0) if bg else None
            program = Program() if cuda else None
            times, work, selected = phase(prompt+step, True, segment, program=program)
            if program:
                submit_static(program, times, ("decode", bg),
                              Round(prompt+step-1, 1, bg, decode_history+len(rounds)+step-1, p.batch+bg),
                              work, length/len(steps))
            if exact_decode:
                intervals.append(sum(times.values()))
            if selected:
                execution.setdefault("decode_samples", []).append(
                    dict(step=step, weight=length/len(steps)/(output-1), kernels=selected))
            for totals, values in ((dec, times), (dec_work, work)):
                for name, value in values.items():
                    if name in ("cp_pair_imbalance_max", "checkpoint_bytes", "attention_workspace_bytes", "moe_workspace_bytes", "moe_max_imbalance", "moe_peak_expert_rows", "moe_max_expert_imbalance"):
                        totals[name] = max(totals[name], value)
                    else:
                        totals[name] += value*length/len(steps)/(output-1)
    if cuda:
        submissions = execution["submissions"]
        execution["cuda_totals"] = dict(
            captures=sum(x["captured"] for x in submissions),
            replays=round(sum(x["weight"] for x in submissions if x["mode"] == "graph")),
            kernels=round(sum(x["kernels"]*x["weight"] for x in submissions)),
            overhead_ms=sum(x["overhead_ms"]*x["weight"] for x in submissions))
    if sm:
        execution["sm_totals"] = {k: pre_work[k]+(output-1)*dec_work[k]
                                  for k in ("cta_blocks", "cta_waves", "sm_preemptions", "sm_delay_ms", "checkpoint_traffic")}
        execution["sm_totals"]["checkpoint_bytes"] = max(pre_work["checkpoint_bytes"], dec_work["checkpoint_bytes"])
    if (cp and not pooled and attn.backend != "split_kv"
            and dec_work["attention_workspace_bytes"] > pre_work["attention_workspace_bytes"]):
        extra = dec_work["attention_workspace_bytes"]-pre_work["attention_workspace_bytes"]
        stages = [replace(s, activation=s.activation+extra) if depth > gdn else s
                  for s, (_, depth, _, gdn, _) in zip(stages, layout)]
    if pooled:
        pool = GraphPool(cuda, p.pp)
        peaks = [replace(x, activation=0) for x in stages]
        for info, (key, seg, decode, att_bytes, expert_bytes, checkpoint, usage) in zip(execution["submissions"], static_pools):
            local = []
            start = 0
            for i, (weights, depth, routed, gdn_count, last) in enumerate(layout):
                if custom:
                    peak = 0
                    for j in range(start, start+depth):
                        scratch, att, experts = usage[keys[j]]
                        if last and j == model.layers-1:
                            scratch = max(scratch, usage.get(head_key, (0,))[0])
                        mem = layer_memory(j, j == model.layers-1, scratch, [seg], att, experts, decode)
                        peak = max(peak, mem.activation)
                    local.append(replace(stages[i], activation=peak, checkpoint=checkpoint_at(i, checkpoint)))
                    start += depth
                    continue
                # Retain the static planner's full-length KV bound. Only
                # temporary workspace is owned by a captured graph.
                mem = memory(m, p, prompt, output, weights, kv, reserve, depth, routed,
                             metadata[i]["scratch"], block, prefix, [seg], gdn_count,
                             states.get("linear_attention", 0), logits, gather_logits, last, chunk,
                             decode_history+active_steps, attention_config=attn, handoff=handoff,
                             attention_workspace=att_bytes, moe_workspace=expert_bytes, decoding=decode)
                local.append(replace(stages[i], activation=mem.activation, checkpoint=checkpoint_at(i, checkpoint)))
            priced, pending = pool.preview(key, local)
            pool.commit(pending)
            info["pool_bytes"] = max(pool.reserved)
            if custom:
                info["pool_by_stage"] = list(pool.reserved)
                info["workspace_by_stage"] = [x.activation for x in local]
            peaks = [max(a, b, key=lambda x: x.total) for a, b in zip(peaks, priced)]
        stages = peaks
        execution["cuda_totals"]["pool_bytes_by_stage"] = pool.reserved
    elif sm:
        checkpoint = max(pre_work["checkpoint_bytes"], dec_work["checkpoint_bytes"])
        stages = [replace(x, checkpoint=checkpoint_at(i, checkpoint)) for i, x in enumerate(stages)]
    ttft, step = sum(pre.values()), sum(dec.values())
    tps = 1000*p.requests*output/(ttft+(output-1)*step)
    mixed = [r["ms"] for r in reports if r["decode_batch"]]
    mixed_mean = sum(mixed)/len(mixed) if mixed else None
    mixed_max = max(mixed, default=None)
    bg_tokens = decode_batch*active_steps*p.dp*p.ep
    combined = tps*(1+bg_tokens/(p.requests*output))
    return Prediction(p, tuple(stages), all(s.total <= resources.capacity for s in stages),
                      ttft, step if output > 1 else None, tps, dict(pre), dict(dec),
                      dict(pre_work), dict(dec_work), tuple(params), tuple(metadata),
                      tuple(reports), mixed_mean, mixed_max, combined, prefill_chunk_size, bg_tokens, execution, decode_intervals=tuple(intervals),
                      extensions={"architecture": dict(layers=audit, total_local_parameters=sum(params),
                                  stage_parameters=params, stage_storage=metadata)} if custom else {})


@extended_search
def search(model: Model, cards: int, *, batches=(1, 2, 4, 8, 16, 32, 64),
           max_ttft_ms=None, max_tpot_ms=None, objective="throughput",
           max_mixed_ms=None, chunk_sizes=None, kv_split_sizes=None, kv_sources=None, dsa_fusion_sizes=None,
           dsa_fusion_modes=None, moe_chunk_counts=None, moe_placements=None, ep_policies=None, ep_sizes=None, migration_policies=None,
           dp_sizes=None, dp_policies=None, dp_migration_policies=None, copy_overlaps=None,
           inflight_limits=None, contention_modes=None, cuda_graph_modes=None, copy_stream_counts=None,
           dma_engine_counts=None, arbitrations=None, priorities=None,
           tp_sizes=None, pp_sizes=None, rank_orders=None, cp_algorithms=None, ring_overlaps=None, cp_sizes=None, pcp_sizes=None, dcp_sizes=None,
           graph_pools=None, sm_preemption_modes=None, preempt_sm_counts=None, pd=None, pd_concurrencies=None,
           pd_prefill_plans=None, pd_routings=None, prefix_cache=None, cache_configs=None,
           min_cache_hit_rate=None, max_cache_hbm_bytes=None, **kwargs):
    """Use exactly cards by default. PD may allow spare cards and optimize SLO goodput."""
    dimensions(cards=cards)
    if kwargs.get("traffic") is not None:
        return search_traffic(**locals())
    if prefix_cache is not None or cache_configs is not None:
        return search_cache(**locals())
    if min_cache_hit_rate is not None or max_cache_hbm_bytes is not None:
        raise ValueError("cache limits require a prefix cache")
    if objective not in ("throughput", "latency") and not (pd is not None and objective == "goodput"):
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
    divisors = [i for i in range(1, cards+1) if cards % i == 0]
    sizes = [kwargs.get("prefill_chunk_size")]
    if chunk_sizes is not None:
        if not chunk_sizes or sizes[0] is not None:
            raise ValueError("supply chunk_sizes or prefill_chunk_size, not both")
        sizes = sorted(set(chunk_sizes))
        for size in sizes:
            dimensions(prefill_chunk_size=size)
    split_sizes = [kwargs.get("kv_splits")]
    if kv_split_sizes is not None:
        if not kv_split_sizes or split_sizes[0] is not None or kwargs.get("attention_backend") != "split_kv":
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
        if (not dsa_fusion_modes or "dsa_fusion_mode" in kwargs
                or any(mode not in FUSION_MODES for mode in dsa_fusion_modes)):
            raise ValueError("supply valid dsa_fusion_modes or a fixed dsa_fusion_mode")
        modes = list(dict.fromkeys(dsa_fusion_modes))
    if dp_sizes is not None and (not dp_sizes or any(type(n) is not int or n not in divisors for n in dp_sizes)):
        raise ValueError("dp_sizes must contain positive divisors of cards")
    ep_candidates = divisors
    if ep_sizes is not None:
        if not ep_sizes or any(type(n) is not int or n not in divisors for n in ep_sizes):
            raise ValueError("ep_sizes must contain positive divisors of cards")
        ep_candidates = sorted(set(ep_sizes))
    replay = kwargs.get("requests") is not None
    if replay and kwargs.get("routing") == "uniform":
        ep_candidates = [n for n in ep_candidates if n == 1]
    configs = [kwargs.get("moe")]
    # Compare EP=1 and EP>1 with identical routing assumptions in a joint sweep.
    if (replay and configs[0] is None and
            any(n > 1 and model.experts and model.experts % n == 0 for n in ep_candidates)):
        configs = [MoEConfig()]
    if moe_chunk_counts is not None or moe_placements is not None:
        cfg = configs[0] or MoEConfig()
        if isinstance(cfg, dict):
            cfg = MoEConfig(**cfg)
        chunks = [cfg.chunks] if moe_chunk_counts is None else moe_chunk_counts
        placements = [cfg.placement] if moe_placements is None else moe_placements
        if not chunks or not placements:
            raise ValueError("empty MoE candidates")
        configs = [replace(cfg, chunks=n, placement=place)
                   for n, place in dict.fromkeys(product(chunks, placements))]
    policies = [kwargs.get("ep_policy", "least_loaded")]
    if ep_policies is not None:
        if not ep_policies or kwargs.get("requests") is None or "ep_policy" in kwargs:
            raise ValueError("ep_policies requires requests and no fixed ep_policy")
        policies = list(dict.fromkeys(ep_policies))
    serving_options = [kwargs.get("serving")]
    for field, choices in (("migration", migration_policies), ("dp_policy", dp_policies),
                           ("dp_migration", dp_migration_policies), ("copy_overlap", copy_overlaps),
                           ("max_inflight", inflight_limits), ("contention", contention_modes)):
        if choices is None:
            continue
        if not choices or not replay:
            raise ValueError(f"{field} sweep requires requests and nonempty candidates")
        configs_in = [ServingConfig(**x) if isinstance(x, dict) else x or ServingConfig()
                      for x in serving_options]
        serving_options = [replace(x, **{field: v}) for x in configs_in for v in dict.fromkeys(choices)]
    if any(x is not None for x in (copy_overlaps, inflight_limits, contention_modes)) and not (kwargs.get("experiment") or {}).get("pipeline", {}).get("streaming"):
        # No DMA means the overlap setting cannot change the schedule.
        serving_options = list(dict.fromkeys(
            replace(x, copy_overlap=0, max_inflight=1, contention="none") if x.dp_migration == "off" else x for x in serving_options))
    cuda_options = [kwargs.get("cuda")]
    for field, choices in (("cuda_graph", cuda_graph_modes), ("copy_streams", copy_stream_counts),
                           ("dma_engines", dma_engine_counts), ("arbitration", arbitrations),
                           ("priority", priorities), ("graph_pool", graph_pools),
                           ("sm_preemption", sm_preemption_modes), ("preempt_sms", preempt_sm_counts)):
        if choices is None:
            continue
        if not choices or (not replay and field not in ("cuda_graph", "graph_pool", "sm_preemption", "preempt_sms")):
            raise ValueError(f"invalid {field} sweep")
        base_options = [CudaConfig(**x) if isinstance(x, dict) else x or CudaConfig() for x in cuda_options]
        cuda_options = [replace(x, **{field: v}) for x in base_options for v in dict.fromkeys(choices)]
    if sm_preemption_modes is not None:
        cuda_options = [replace(x, cta_schedule=True) for x in cuda_options]
    if graph_pools is not None:
        if cuda_graph_modes is None and not kwargs.get("cuda"):
            cuda_options = [replace(x, cuda_graph=True) for x in cuda_options]
        cuda_options = list(dict.fromkeys(x if x.cuda_graph else replace(x, graph_pool="off") for x in cuda_options))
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
    for field, choices, default_value in (("cp_algorithm", cp_algorithms, "ring"), ("ring_overlap", ring_overlaps, 0.)):
        if choices is not None and (not choices or field in kwargs):
            raise ValueError("provide either fixed or nonempty sweep for "+field)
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
    for tp, pp, ep, cp, pcp, dcp, algorithm, overlap, source, topo, size, splits, fusion, mode, cfg, ep_policy, serving, cuda in product(
            candidates(tp_sizes), candidates(pp_sizes), ep_candidates, *axes, fabrics, sizes, split_sizes, fusion_sizes, modes, configs, policies, serving_options, cuda_options):
        if (tp == 1 or cp*pcp == 1) and topo != fabrics[0]:
            continue
        dp, remainder = divmod(cards, tp*pp*ep*cp*pcp)
        if dp_sizes is not None and dp not in dp_sizes:
            continue
        if remainder or (ep > 1 and not model.experts and not (kwargs.get('experiment') or {}).get('architecture', {}).get('layers')) or (ep == 1 and ep_policy != policies[0]):
            continue
        for b in batches:
            try:
                r = predict(model, Plan(tp, pp, dp, ep, b, cp, pcp, dcp), **dict(kwargs, kv_source=source, topology=topo, cp_algorithm=algorithm, ring_overlap=overlap, prefill_chunk_size=size,
                                                                     kv_splits=splits, dsa_fusion=fusion,
                                                                     dsa_fusion_mode=mode, moe=cfg, serving=serving, cuda=cuda, ep_policy=ep_policy))
            except Incompatible:
                if kwargs.get("experiment") or kwargs.get("review_decode") or kwargs.get("requests") is not None or cfg is not None:
                    continue
                break
            if not r.fits:
                if kwargs.get("experiment") or kwargs.get("review_decode") or cfg is not None or kwargs.get("max_num_batched_tokens", DEFAULT_MAX_NUM_BATCHED_TOKENS):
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
    steps = kwargs.get("output", 128)-1
    if objective == "latency" and kwargs.get("requests") is not None:
        return sorted(results, key=lambda r: (r.metrics["latency_ms"]["mean"], -r.output_tps))
    if objective == "latency":
        return sorted(results, key=lambda r: (r.ttft_ms+steps*(r.tpot_ms or 0), -r.output_tps))
    return sorted(results, key=lambda r: (-r.output_tps, r.ttft_ms))
