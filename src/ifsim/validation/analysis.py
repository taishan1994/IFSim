"""Reports derived from the same local operation graph as the planner."""
from collections import Counter
from dataclasses import asdict, replace

from ifsim.operators.blocks import layer, kv_heads, layer_groups
from ifsim.hardware.execution import ExecutionProfile, Scenario, resolve_execution
from ifsim.execution_engine.cuda import CudaConfig, as_cuda_config
from ifsim.serving import ServingConfig
from ifsim.serving.continuous import ContinuousResult
from ifsim.distributed.plan import Plan
from ifsim.hardware.device import WIDTH, DEVICES
from ifsim.hardware.core import dimensions
from ifsim.serving.schedule import DEFAULT_MAX_NUM_BATCHED_TOKENS
from ifsim.planner import predict, Incompatible, GIB
from ifsim.operators.precision import policy, kv_width, tensor_crossover
from ifsim.operators.moe import MoEConfig
from ifsim.hardware.roofline import critical_rows, overlap
from ifsim.operators.coverage import expert_coverage


def parameters(model):
    """Unique logical parameters represented by the graph, excluding TP replication."""
    m = model
    routed = sum(m.routed(i) for i in range(m.layers))
    groups = Counter(embedding=m.vocab*m.hidden, final_norm=m.hidden,
                     head=0 if m.tied else m.vocab*m.hidden)
    for is_moe, count in layer_groups(m):
        if not count:
            continue
        for op in layer(m, Plan(), is_moe, 1, False, 2, 2):
            if op.weights:
                prefix = "moe." if is_moe is True else "dense."
                if m.layer_types and op.name not in ("gate_up", "down", "add_norm"):
                    prefix = "gdn." if is_moe == "linear_attention" else "gqa."
                groups[prefix+op.name.removeprefix("gdn_")] += count*op.weights
    total = sum(groups.values())
    expert = 3*m.hidden*m.expert_dim*routed
    # Full vocabulary head is accessed even when the embedding table is tied.
    active = total - expert*(m.experts-m.top)
    if not m.tied:
        active -= (m.vocab-1)*m.hidden
    return dict(total=total, active_per_token=active, routed_layers=routed,
                routed_expert_weights=expert*m.experts, by_module=dict(groups))


def _inventory(m, p, options):
    from ifsim.model.architecture import compile_layers

    specs = ((options.get("experiment") or {}).get("architecture") or {}).get("layers")
    if specs is None:
        return parameters(m), []
    compiled = compile_layers(m, p, specs)
    groups = Counter(embedding=m.vocab*m.hidden, final_norm=m.hidden,
                     head=0 if m.tied else m.vocab*m.hidden)
    rows = []
    idle = experts = 0
    for i, (z, tag) in enumerate(compiled):
        count = 0
        projections = []
        for op in layer(z, Plan(), tag or bool(z.experts), 1, False, 2, 2,
                        detailed=bool(m.layer_types or options.get("detailed"))):
            if op.weights:
                groups[f"{i}.{op.name}"] += op.weights
                count += op.weights
        for op in layer(z, replace(p,batch=1),tag or bool(z.experts),1,False,2,2,
                        detailed=bool(m.layer_types or options.get("detailed"))):
            if op.shape:
                _,k,n,*_ = op.shape
                overrides=options.get('quant_overrides') or {}
                dtype=options.get('dtype','bf16')
                q=overrides.get(f'{i}.{op.name}',overrides.get(op.name,options.get('quant') or dtype))
                spec=policy(q)
                hw=options.get('device',DEVICES['h100']).hardware(spec.compute)
                projections.append(dict(name=op.name,k=k,n=n,critical_rows=tensor_crossover(k,n,spec,hw)))
        if z.experts:
            one = 3*z.hidden*z.expert_dim
            idle += one*(z.experts-z.top)
            experts += one*z.experts
        width = kv_width(z, options.get("kv_dtype", "bf16"), options.get("kv_group_size"))
        n = z.latent+z.rope+z.index_dim if z.latent else 2*kv_heads(z, p)*z.dim
        kv = 0 if tag == "linear_attention" else width*n*p.batch/p.kv_ranks
        rows.append(dict(layer=i, attention=specs[i]["attention"], logical=count,projections=projections,
                         kv_bytes_per_position=kv, experts=z.experts, window=z.window))
    total = sum(groups.values())
    active = total-idle-(0 if m.tied else (m.vocab-1)*m.hidden)
    return dict(total=total, active_per_token=active, routed_layers=sum(bool(z.experts) for z,_ in compiled),
                routed_expert_weights=experts, by_module=dict(groups)), rows


def analyze(model, plan=Plan(), *, overlap_fraction=0, **options):
    """Single-plan accounting, thresholds and conditional estimates."""
    m, p = model, plan
    if options.get("sliding_window") is not None:
        m = replace(m, window=options["sliding_window"])
    result = predict(m, p, **options)
    inventory, layers = _inventory(m, p, options)
    from .attribution import attribution
    integrated_report=attribution(result)
    if options.get("traffic") is not None or options.get("requests") is not None or options.get("pd") is not None or options.get("prefix_cache") is not None:
        if overlap_fraction:
            raise ValueError("continuous replay uses serial kernel timing")
        return dict(prediction=asdict(result), parameters=inventory, **integrated_report, **({'layers':layers} if layers else {}))
    device = options.get("device", DEVICES["h100"])
    dtype = options.get("dtype", "bf16")
    w = WIDTH[dtype]
    kv = kv_width(m, options.get("kv_dtype", "bf16"), options.get("kv_group_size"))
    hw = device.hardware(dtype)
    row = (m.latent+m.rope+m.index_dim if m.latent else 2*kv_heads(m, p)*m.dim)
    per_position = kv*row*(m.layers-m.gdn_layers)*p.batch/p.kv_ranks
    projected = m.heads//p.tp
    name = "q_up" if m.latent else "qkv"
    n = projected*(m.nope+m.rope) if m.latent else (projected+2*kv_heads(m, p))*m.dim
    if m.layer_types:
        name = "qz_kv"
        n += projected*m.dim
    k = (m.q_rank or m.hidden) if m.latent else m.hidden
    quant = options.get("quant") or ("nvfp4" if dtype == "nvfp4" else None)
    overrides = options.get("quant_overrides") or {}
    index = m.layer_types.index("full_attention") if "full_attention" in m.layer_types else 0
    q = overrides.get(f"{index}.{name}", overrides.get(name, quant))
    if q is not None:
        spec = policy(q)
        hw = device.hardware(spec.compute)
        critical = tensor_crossover(k, n, spec, hw)
    else:
        critical = critical_rows(n, k, hw, w)
    report = dict(prediction=asdict(result), parameters=inventory, **integrated_report,
                  global_requests=p.requests, cards=p.cards, peak_gib=result.peak.total/GIB,
                  ridge_flop_per_byte=hw.tensor/hw.hbm,
                  projection=name, critical_projection_rows=critical,
                  kv_bytes_per_position=per_position,
                  resident_parameters_by_stage=list(result.stage_parameters))
    if layers:
        per_position = sum(x["kv_bytes_per_position"] for x in layers)
        for item, info in zip(layers, result.extensions["architecture"]["layers"]):
            item.update({k:info[k] for k in ("stage","storage","cache_bytes","state_bytes","weights") if k in info})
        report.update(layers=layers, kv_bytes_per_position=per_position,
                      resident_storage_by_stage=list(result.stage_storage))
        # No single projection describes mixed layer geometries.
        report.pop("critical_projection_rows")
        report["projection"] = "per_layer"
    report["schedule"] = dict(chunks=len(result.chunk_report),
                              prefill_tokens=sum(r["query"] for r in result.chunk_report)*p.requests,
                              background_tokens=result.background_tokens,
                              mixed_tpot_ms=result.mixed_tpot_ms, mixed_max_ms=result.mixed_max_ms,
                              combined_output_tps=result.combined_output_tps)
    if result.execution:
        report["critical_rows_basis"] = "ideal_tensor_hbm"
    if quant or overrides:
        if not layers:
            report["projection_layer"] = index
        report["conversion_tops"] = (hw.conversion or hw.scalar)/1e12
        report["quantization"] = dict(default=asdict(policy(quant or "bf16")),
                                      overrides={k: asdict(policy(v)) for k, v in overrides.items()})
    if m.layer_types and not layers:
        report["gdn_state_bytes"] = sum(v for k, v in result.prefill_work.items()
                                        if k.endswith(".state_bytes"))
        report["gdn_layers"] = m.gdn_layers
        report["gated_gqa_layers"] = m.layers-m.gdn_layers
    if m.experts and not layers:
        report["decode_expert_coverage_per_group"] = expert_coverage(
            m.experts, m.top, p.batch*p.ep)
    for phase, times, work in (("prefill", result.prefill_ms, result.prefill_work),
                               ("decode", result.decode_ms, result.decode_work)):
        if times:
            report[phase+"_top_ms"] = sorted(times.items(), key=lambda item: -item[1])[:5]
            local = work["local_ms"]
            hidden = work.get("moe_hidden_ms", 0)+work.get("ring_hidden_ms", 0)
            submit = times.get("cuda_submit", 0)
            adjusted=sum(times.get(k,0) for k in result.extensions)
            comm = max(0, sum(times.values())-adjusted-local-submit)+hidden
            if adjusted:
                report[phase+"_experiment_delta_ms"]=adjusted
            if options.get("moe") is not None:
                report[phase+"_moe"] = {k: v for k, v in work.items() if k.startswith("moe_")}
            report[phase+"_scenario_ms"] = dict(
                local=local, communication=comm, full_overlap=submit+max(local, comm),
                serialized=submit+local+comm, partial=submit+overlap([local, comm], overlap_fraction))
            if work.get("ring_raw_ms"):
                report[phase+"_scenario_ms"].update(ring_hidden=work["ring_hidden_ms"], scheduled=sum(times.values()))
            if submit:
                report[phase+"_scenario_ms"]["cuda_submit"] = submit
            if options.get("moe") is not None:
                report[phase+"_scenario_ms"].update(moe_hidden=hidden, scheduled=sum(times.values()))
    if not layers and not m.latent and result.decode_work and result.background_tokens <= sum(
            r["decode_batch"] for r in result.chunk_report)*p.dp*p.ep:
        # Compare local matrix weight traffic against the history read across all layers.
        accessed = result.decode_work["matrix_bytes"]
        if not m.layer_types and not (quant or overrides):
            # Legacy reports excluded the vocabulary projection.
            accessed -= ((m.vocab+p.tp-1)//p.tp)*m.hidden*w
        threshold = accessed/per_position
        report["kv_crossover_history"] = threshold
        report["kv_crossover_reachable"] = threshold <= min(m.context-1, (m.window or m.context)-1)
    return report


def sensitivity(model, plan, axis, values, **options):
    """Change one workload, hardware or parallel parameter at a time."""
    rows = []
    for value in values:
        p, opts = plan, options.copy()
        candidate = model
        if opts.get("requests") is not None and axis in ("prompt", "output"):
            opts["requests"] = [dict(r if isinstance(r, dict) else vars(r), **{axis: value})
                                for r in opts["requests"]]
        elif axis.startswith("moe_") and axis[4:] in MoEConfig.__dataclass_fields__:
            cfg = opts.get("moe") or MoEConfig()
            if isinstance(cfg, dict):
                cfg = MoEConfig(**cfg)
            opts["moe"] = replace(cfg, **{axis[4:]: value})
        elif axis == "index_top":
            if not model.index_top or type(value) is not int or value <= 0:
                raise ValueError("index_top requires DSA and a positive integer")
            candidate = replace(model, index_top=value)
        elif axis in vars(plan):
            p = replace(plan, **{axis: value})
        elif axis in Scenario.__dataclass_fields__:
            factors = opts.get("scenario") or Scenario()
            if isinstance(factors, dict):
                factors = Scenario(**factors)
            opts.update(performance_model="scenario", scenario=replace(factors, **{axis: value}))
        elif axis in DEVICE_FIELDS or axis in ExecutionProfile.__dataclass_fields__:
            device = opts.get("device", DEVICES["h100"])
            mode = opts.get("performance_model", "ideal")
            if axis not in DEVICE_FIELDS and mode == "ideal":
                mode = opts["performance_model"] = "hardware_aware"
            if mode != "ideal":
                opts["execution_profile"], _ = resolve_execution(
                    device, mode, opts.get("execution_profile"), opts.get("scenario"))
            if axis in DEVICE_FIELDS:
                opts["device"] = replace(device, **{axis: value})
            else:
                opts["execution_profile"] = replace(opts["execution_profile"], **{axis: value})
        elif axis in CudaConfig.__dataclass_fields__:
            cfg = opts.get("cuda") or CudaConfig()
            if isinstance(cfg, dict):
                cfg = as_cuda_config(cfg)
            opts["cuda"] = replace(cfg, **{axis: value})
        elif axis in ServingConfig.__dataclass_fields__:
            config = opts.get("serving") or ServingConfig()
            if isinstance(config, dict):
                config = ServingConfig(**config)
            opts["serving"] = replace(config, **{axis: value})
        elif axis in ("kv_source", "reshard_startup_us", "cp_algorithm", "ring_overlap", "ep_policy", "dsa_sort", "dsa_fusion_mode", "dsa_barrier_ns", "dsa_transaction_bytes",
                      "dsa_gather_latency_ns", "dsa_gather_parallelism", "sliding_window", "dsa_layout", "dsa_fusion", "dsa_sinks",
                      "attention_backend", "attention_q_tile", "attention_kv_tile", "kv_splits",
                      "page_entry_bytes", "attention_saturation_ctas", "performance_model", "prompt", "output", "dtype", "kv_dtype", "routing", "block",
                      "prefix", "topology", "reserve", "chunk", "logits_to_keep",
                      "quant", "kv_group_size", "prefill_chunk_size", "gdn_chunk_size",
                      "cached_tokens", "decode_batch", "decode_history", "decode_steps", "max_num_batched_tokens",
                      "target_ttft_ms", "target_tpot_ms", "max_cache_pages"):
            opts[axis] = value
        else:
            raise ValueError(f"Unknown sensitivity axis: {axis}")
        if axis == "kv_source" and isinstance(value, Plan):
            value = asdict(value)
        try:
            r = predict(candidate, p, **opts)
        except Incompatible:
            rows.append(dict(value=value, status="incompatible"))
            continue
        if isinstance(r, ContinuousResult):
            mixed = [x["ms"] for x in r.timeline if len({l["decode"] for l in x["lanes"]}) > 1]
            rows.append(dict(value=value, status="ok", cards=p.cards, requests=len(r.requests),
                             ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms, tps=r.output_tps,
                             peak_gib=r.peak_bytes/GIB, chunks=len(r.timeline),
                             mixed_max_ms=r.mixed_max_ms,
                             mixed_tpot_ms=sum(mixed)/len(mixed) if mixed else None,
                             metrics=r.metrics, ttft_slo=r.ttft_slo, tpot_slo=r.tpot_slo,
                             joint_slo=r.joint_slo))
            continue
        rows.append(dict(value=value, status="ok" if r.fits else "oom",
                         cards=p.cards, requests=p.requests, ttft_ms=r.ttft_ms,
                         tpot_ms=r.tpot_ms, tps=r.output_tps, peak_gib=r.peak.total/GIB,
                         chunks=len(r.chunk_report), mixed_max_ms=r.mixed_max_ms,
                         mixed_tpot_ms=r.mixed_tpot_ms))
    return rows


DEVICE_FIELDS = frozenset(vars(DEVICES["h100"]))


def scaling(model, plans, *, mode="strong", **options):
    """Compare to the first feasible plan, checking workload equivalence."""
    if mode not in ("strong", "weak"):
        raise ValueError("mode must be strong or weak")
    plans = list(plans)
    dimensions(plans=len(plans))
    base = plans[0]
    rows = []
    for p in plans:
        ratio = p.cards/base.cards
        target = base.requests if mode == "strong" else base.requests*ratio
        if p.requests != target:
            raise ValueError("strong requires fixed requests, weak requires fixed requests/card")
        r = predict(model, p, **options)
        if not r.fits:
            raise ValueError("Scaling requires feasible plans")
        if not rows:
            baseline = r.output_tps
        gain = r.output_tps/baseline
        rows.append(dict(cards=p.cards, requests=p.requests, throughput_gain=gain,
                         efficiency=gain/ratio, tps=r.output_tps))
    return rows


def max_batch(model, plan=Plan(), *, limit=65536, max_ttft_ms=None, max_tpot_ms=None,
              max_mixed_ms=None, **options):
    """Binary search within intervals where the effective prompt chunk is fixed."""
    if options.get("requests") is not None:
        raise ValueError("use search with batches for continuous replay")
    # Candidate probes need timings and capacity only, never per-kernel reports.
    options["kernel_details"] = False
    dimensions(limit=limit)
    budget = options.get("max_num_batched_tokens", DEFAULT_MAX_NUM_BATCHED_TOKENS)
    available = limit
    if budget is not None:
        dimensions(max_num_batched_tokens=budget)
        available = budget-options.get("decode_batch", 0)
    hi = min(limit, available)
    if budget is not None and hi > 1:
        # Bound the range before simulating thousands of tiny rounds. Foreground
        # cache is affine in batch even with shared pages. Discard scratch and
        # background cache to obtain a necessary (optimistic) capacity bound.
        fixed = dict(options, max_num_batched_tokens=None, prefill_chunk_size=None,
                     decode_batch=0, decode_history=0, decode_steps=None, exact_decode=False)
        one, two = (predict(model, replace(plan, batch=b), **fixed) for b in (1, 2))
        capacity = options.get("device", DEVICES["h100"]).gib*GIB
        for a, b in zip(one.stages, two.stages):
            increment = b.cache-a.cache
            if increment > 0:
                hi = min(hi, 1+int((capacity-a.weights-a.reserve-a.cache)//increment))
    cap = options.get("prefill_chunk_size") or options.get("prompt", 512)
    cap = min(cap, options.get("prompt", 512)-options.get("cached_tokens", 0))
    while hi > 0:
        # floor(available/batch) changes at integer breakpoints. Moving to a
        # larger chunk cannot increase the number of background decode steps.
        lower = 1
        if budget is not None and available//hi < cap:
            lower = available//(available//hi+1)+1
        if budget is not None and options.get("decode_steps") and available != budget and budget//hi < cap:
            lower = max(lower, budget//(budget//hi+1)+1)
        left, right = lower-1, hi
        while left < right:
            mid = (left+right+1)//2
            try:
                r = predict(model, replace(plan, batch=mid), **options)
            except Incompatible:
                right = mid-1
                continue
            if (r.fits and (max_ttft_ms is None or r.ttft_ms <= max_ttft_ms)
                    and (max_tpot_ms is None or (r.tpot_ms or 0) <= max_tpot_ms)
                    and (max_mixed_ms is None or (r.mixed_max_ms or 0) <= max_mixed_ms)):
                left = mid
            else:
                right = mid-1
        if left >= lower:
            return left
        hi = lower-1
    return 0
