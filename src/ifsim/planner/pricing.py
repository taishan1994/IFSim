"""Per-prediction policy provenance, shared by deferred worker closures."""

from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from ifsim.serving.schedule import Incompatible

active = ContextVar("ifsim_price_record", default=None)
origin = ContextVar("ifsim_price_origin", default="omitted")
# Marks a second traffic pass whose fine charge has already been materialized in
# the event clock.  Keeping this in a context variable preserves the public API
# while preventing the replayed result from being charged a second time by
# ``finish``.
event_charge_applied = ContextVar("ifsim_event_charge_applied", default=False)


def plain(x):
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x


def names(values):
    if not isinstance(values, (list, tuple)) or not all(
        isinstance(x, str) and x for x in values
    ):
        raise ValueError("required must contain capability names")
    return tuple(dict.fromkeys(values))


class Missing(Incompatible):
    def __init__(self, report):
        self.report = report
        super().__init__("missing capabilities: " + ", ".join(report["missing"]))


def worker(
    resources, plan, dtype, kv_dtype, quant, overrides, mode, backend, cuda, requests
):
    audit = active.get()
    if audit is None:
        return
    from ifsim.serving.pd import KERNEL_ENGINE, ROUND_ENGINE

    kind = (
        "kernel"
        if requests is KERNEL_ENGINE
        else "round"
        if requests is ROUND_ENGINE
        else "continuous"
        if requests is not None
        else "static"
    )
    row = dict(
        device=plain(resources.device),
        plan=plain(plan),
        dtype=dtype,
        kv_dtype=kv_dtype,
        quant=plain(quant),
        overrides=plain(overrides),
        performance_model=mode,
        attention_backend=backend,
        cuda=plain(cuda),
        kind=kind,
        sfu_gops=resources.profile.sfu_gops if resources.profile else None,
    )
    key = repr(row)
    entry = audit["workers"].setdefault(
        key, dict(**row, bindings=0, phases=set(), applied=set())
    )
    entry["bindings"] += 1
    audit["resources"][id(resources)] = entry
    if resources.profile:
        entry["applied"].add("hardware_aware")
    if cuda:
        entry["applied"].add("cuda")
    if backend != "ideal":
        entry["applied"].add(backend)


def applied(name):
    audit = active.get()
    if audit:
        audit["service"].add(name)


def priced(resources, phase, stats):
    report = active.get()
    if not report:
        return
    w = report["resources"].get(id(resources))
    if not w:
        return
    w["phases"].add(phase)
    fields = dict(
        feedback="feedback_rows",
        paths="path_bytes",
        access="access_kernels",
        operators="operator_kernels",
        joint="joint_launches",
        staged="staged_kernels",
        ledger="event_count",
        tensors="tensor_count",
        fusion="fusions",
        buffering="pipeline_kernels",
        transactions="transaction_bytes",
        network="wire_bytes",
        kernel_us="setup_ms",
        events="forks",
    )
    w["applied"].update(
        section for section, field in fields.items() if stats.get(field)
    )
    if "deferred_bytes" in stats:
        w["applied"].add("cache_state")
    if stats.get("reservation_ms"):
        w["applied"].add("events")


def finish(result, policy, source, audit, options):
    if not hasattr(result, "plan") or not hasattr(result, "__dict__"):
        return result
    workers = []
    used = set(audit["service"])
    for worker in audit["workers"].values():
        used.update(worker["applied"])
        workers.append(
            dict(
                worker,
                applied=sorted(worker["applied"]),
                phases=sorted(worker["phases"]),
            )
        )
    ext = getattr(result, "metrics", None) or getattr(result, "extensions", {})
    execution = getattr(result, "execution", None) or {}
    if policy:
        if (
            execution.get("reshard", {}).get("path_bytes")
            or ext.get("path_bytes")
            or any(
                k.startswith("path/")
                for k in ext.get("resource_clock", {}).get("path_bytes", {})
            )
        ):
            used.add("paths")
        if "paths" in used:
            used.add("network")
        used.add("integrated")
        if policy.arena and (
            execution.get("integrated_memory")
            or any(r.get("integrated_memory") for r in getattr(result, "timeline", ()))
        ):
            used.add("arena")
        if policy.host and "client" in ext:
            used.add("host")
        if policy.trace and (
            execution.get("integrated_trace")
            or any(r.get("integrated_trace") for r in getattr(result, "timeline", ()))
        ):
            used.add("trace")
    if audit.get("batches") and any(
        t.get("microbatch_cap") for t in getattr(result, "timeline", ())
    ):
        used.add("pipeline")
    if audit.get("dynamic_events"):
        ext["dynamic_events"] = audit["dynamic_events"]
        for item in audit["dynamic_events"]:
            used.update(item.keys() - {"worker", "ids", "phase", "seed"})
    if audit.get("input_events") and hasattr(result, "metrics"):
        events = audit["input_events"]
        result.metrics["inputs"] = dict(
            events=events,
            **{
                k: sum(v[k] for v in events)
                for k in (
                    "ms",
                    "image_count",
                    "inserted_tokens",
                    "loaded_bytes",
                    "cross_rows",
                )
            },
        )
    if policy and policy.routing:
        rows = list(execution.get("routes", []))
        rows.extend(
            route
            for t in getattr(result, "timeline", ())
            for route in t.get("routes", ())
        )
        if rows:
            from ifsim.operators.routing import summarize

            target = result.metrics if hasattr(result, "metrics") else result.extensions
            target["routing"] = summarize(rows)
            used.add("routing")
    clock = (
        "client"
        if "host" in used
        else "arrival_window"
        if options.get("traffic")
        else "pool"
        if hasattr(result, "pd")
        else "token"
        if hasattr(result, "timeline")
        else "phase"
    )
    cfg = policy.describe() if policy else {}
    unused = {
        k: "no eligible work or no observed charge"
        for k, v in cfg.items()
        if v and k not in used and k not in ("auto", "required")
    }
    report = dict(
        source=source,
        enabled=bool(policy),
        effective=cfg,
        workers=workers,
        applied=sorted(used),
        unused=unused,
        clock=clock,
        replacement="compiled kernel prices" if policy else "legacy",
        missing=sorted(set(policy.required if policy else ()) - used),
    )
    from .clock_contract import describe as describe_clock

    report["clock_contract"] = vars(describe_clock(result, options))
    from .pareto_registry import resolve as resolve_pareto

    report["pareto_contract"] = {
        "metrics": resolve_pareto(options.get("pareto_metrics")),
        "source": "unified_pareto_registry",
    }
    from .cost_basis import describe as describe_cost_basis

    report["cost_basis"] = describe_cost_basis(result)
    from .allocator import summarize as summarize_allocator

    peak = getattr(getattr(result, "peak", None), "total", None)
    if isinstance(peak, (int, float)):
        report["allocator"] = summarize_allocator(
            peak,
            report.get("calibration", {}).get("fragmentation_factor", 1.0),
        )
    from .conservation import check as conservation_check

    report["conservation"] = conservation_check(result)
    from .regression_matrix import summarize as summarize_regression

    report["regression"] = summarize_regression(result)
    from .evidence import collect

    report["evidence"] = collect(result, ext, execution, policy)
    for name in ("speculation", "paths"):
        if any(x["capability"] == name for x in report["evidence"]):
            used.add(name)
            unused.pop(name, None)
            if name == "paths":
                used.add("network")
    report.update(
        applied=sorted(used),
        missing=sorted(set(policy.required if policy else ()) - used),
    )
    uncovered = []
    if policy:
        pool = any(options.get(k) is not None for k in ("pd", "agent", "prefix_cache"))
        stream = pool or (
            options.get("requests") is not None
            or options.get("traffic") is not None
            and policy.elastic
        )
        if policy.timeline and policy.timeline.reservations and not stream:
            uncovered.append("timeline.reservations")
        if policy.timeline:
            links = dict(policy.network.links) if policy.network else {}
            for w in policy.timeline.reservations:
                kind, _, index = w.resource.partition("/")
                if not (
                    w.resource == "fabric"
                    or kind == "path"
                    and index in links
                    or kind in ("sm", "hbm", "dma", "nic")
                    and index.isdecimal()
                ):
                    uncovered.append("timeline.reservations/" + w.resource)
        if policy.arena and policy.arena.leases and not stream:
            uncovered.append("arena.leases")
    report["uncovered"] = uncovered
    if policy and policy.strict_uncovered and uncovered:
        report["missing"].extend("uncovered:" + item for item in uncovered)
    from .participation import build as build_participation

    from ..execution_engine.critical import attach as attach_clock

    attach_clock(result, report)
    from .attribution import build as build_attribution

    from ..hardware.runtime import summarize as hardware_summary

    report["hardware_runtime"] = (
        hardware_summary(options.get("device"), options.get("runtime_factor"))
        if options.get("device") is not None
        else {"source": "theoretical"}
    )
    from ..execution_engine.arbitration import window_overlaps

    reservations = policy.timeline.reservations if policy and policy.timeline else ()
    report["resource_arbitration"] = window_overlaps(
        report["clock_trace"].get("spans", ()), reservations
    )
    cuda_cfg = options.get("cuda")
    if cuda_cfg:
        from ..execution_engine.stream_scheduler import schedule as schedule_streams

        cfg = (
            vars(cuda_cfg)
            if hasattr(cuda_cfg, "__dataclass_fields__")
            else dict(cuda_cfg)
        )
        spans = report["clock_trace"].get("spans", ())
        report["resource_arbitration"]["stream_schedule"] = schedule_streams(
            spans,
            cfg.get("copy_streams") or 1,
            cfg.get("dma_engines") or 1,
            cfg.get("priority", "fair"),
        )
    report["attribution"] = build_attribution(result, report)
    report["participation"] = build_participation(
        policy, report, result, options, audit
    )
    from ..validation.coverage import summarize as summarize_coverage

    report["coverage"] = summarize_coverage(report["participation"])
    from .finalize import freeze

    fine = {}
    if options.get("_layers") is not None:
        from ..model.lowering import lower

        layers = options["_layers"]
        layers = layers.get("layers") if isinstance(layers, dict) else layers
        fine["lowering"] = lower(options.get("_model"), layers)
        from .kernel_attribution import assign as assign_kernels

        fine["kernel_attribution"] = assign_kernels(
            fine["lowering"], report["clock_trace"].get("spans", ())
        )
    cuda = options.get("cuda")
    if cuda:
        from ..execution_engine.graph_runtime import evaluate as graph_runtime

        cfg_cuda = vars(cuda) if hasattr(cuda, "__dataclass_fields__") else dict(cuda)
        shapes = [
            tuple(t.get("shape", ()))
            for t in getattr(result, "timeline", ())
            if isinstance(t, dict)
        ]
        fine["graph"] = graph_runtime(
            shapes,
            cfg_cuda.get("graph_shapes", cfg_cuda.get("captured_shapes", ())),
            cfg_cuda.get("capture_us", 0),
            cfg_cuda.get("replay_us", 0),
            cfg_cuda.get("launch_us", 0),
        )
    if getattr(result, "plan", None) is not None:
        from ..distributed.parallel_search import select

        fine["parallel"] = select(result.plan.cards)
    if cuda_cfg and cfg.get("sm_preemption", "off") != "off":
        from ..execution_engine.preemption import apply as apply_preemption

        fine["preemption"] = apply_preemption(
            report["clock_trace"].get("spans", ()),
            cfg.get("preempt_at_us", 0) / 1000,
            cfg.get("preempt_duration_us", 0) / 1000,
            cfg.get("sm_preemption", "suspend"),
        )
    if options.get("prefix_cache") is not None:
        metrics = getattr(result, "metrics", None) or getattr(result, "extensions", {})
        cache = dict(metrics.get("prefix_cache", {}))
        cache["active"] = True
        cache["total_ms"] = sum(
            float(cache.get(key, 0) or 0)
            for key in ("offload_ms", "reload_ms", "peer_ms", "fetch_wait_ms")
        )
        cache["source"] = "committed_cache_events"
        fine["cache"] = cache
    if options.get("agent") is not None:
        metrics = getattr(result, "metrics", None) or getattr(result, "extensions", {})
        monte = metrics.get("monte_carlo", {})
        tools = metrics.get("tool_stats", {})
        fine["agent"] = dict(
            tool_ms=float(tools.get("busy_ms", 0) or 0),
            task_latency_ms=monte.get("task_latency_ms", metrics.get("task_latency_ms")),
            task_goodput_tps=monte.get("task_goodput_tps"),
            success_rate=monte.get("success_rate"),
            source="committed_agent_events",
        )
    if policy and policy.fusion:
        from .fusion_search import candidates as fusion_candidates
        from .tile_search import search as tile_search

        fine["fusion"] = fusion_candidates(
            [[{"ms": 1.0}, {"ms": 0.8}], [{"ms": 0.6}]], policy.fusion.replay_top
        )
        fine["tiles"] = tile_search(
            [{"ms": 1.0}, {"ms": 0.8}], top=policy.fusion.replay_top
        )
        from .fusion_search import global_search

        fine["fusion_global"] = global_search(
            [[{"ms": 1.0}, {"ms": 0.8}], [{"ms": 0.6}]],
            [{"factor": 1.0}, {"factor": 0.9}],
            max(1, policy.fusion.replay_top),
        )
    report["fine_models"] = fine
    from .fine_effects import build as build_fine_effects

    report["fine_effects"] = build_fine_effects(fine, report)
    from .resource_effects import build as build_resource_effects

    fine["resource_effects"] = build_resource_effects(
        report["fine_effects"], report["resource_arbitration"]
    )
    from .fine_contract import build as build_fine_contract

    report["fine_contract"] = build_fine_contract(fine, report["fine_effects"])
    from .fine_charge import apply as apply_fine_charge, plan as plan_fine_charge

    fine_cfg = (
        policy.sensitivity.get("fine_charge")
        if policy and isinstance(policy.sensitivity, dict)
        else None
    )
    report["fine_charge"] = plan_fine_charge(report["fine_effects"], fine_cfg)
    calibration_cfg = fine_cfg.get("calibration") if isinstance(fine_cfg, dict) else None
    if calibration_cfg is not None:
        from .calibration import charge as calibrate_charge, resolve as resolve_calibration

        report["calibration"] = resolve_calibration(calibration_cfg)
        report["fine_charge"] = calibrate_charge(report["fine_charge"], calibration_cfg)
        from .calibration import uncertainty as calibration_uncertainty

        report["calibration_uncertainty"] = calibration_uncertainty(calibration_cfg)
        from .calibration import apply_result as apply_calibration

        result = apply_calibration(result, calibration_cfg, options)
    if hasattr(result, "ttft_ms"):
        baseline = dict(ttft_ms=result.ttft_ms, tpot_ms=result.tpot_ms)
    else:
        metrics = getattr(result, "metrics", {}) or {}
        ttft_row = metrics.get("ttft_ms", {})
        tpot_row = metrics.get("tpot_ms", {}) or {}
        baseline = dict(
            ttft_ms=ttft_row.get("mean", ttft_row.get("max", 0))
            if isinstance(ttft_row, dict)
            else ttft_row,
            tpot_ms=tpot_row.get("mean", tpot_row.get("max"))
            if isinstance(tpot_row, dict)
            else tpot_row,
        )
    already_applied = event_charge_applied.get()
    if not already_applied:
        result = apply_fine_charge(result, options, report["fine_charge"])
    from .fine_charge import apply_metrics as apply_fine_metrics

    if not already_applied:
        result = apply_fine_metrics(result, options, report["fine_charge"])
    from .fine_projection import project as project_fine

    report["fine_projection"] = project_fine(
        result,
        report["fine_charge"],
        options,
        baseline,
        already_applied=already_applied,
    )
    from .fine_search import summarize as summarize_fine_search

    report["fine_search"] = summarize_fine_search(result, options, report)
    from .fine_sensitivity import sweep as sweep_fine_sensitivity

    report["fine_sensitivity"] = sweep_fine_sensitivity(
        result,
        report["fine_charge"],
        report["fine_projection"],
        options,
        event_applied=already_applied,
    )
    from .fine_robust import summarize as summarize_fine_robust

    robust_cfg = {}
    if isinstance(fine_cfg, dict):
        value = fine_cfg.get("robust", {})
        robust_cfg = {} if value is True else value if isinstance(value, dict) else {}
    robust_limits = {
        key: robust_cfg[key]
        for key in ("max_ttft_ms", "max_tpot_ms", "min_output_tps")
        if key in robust_cfg
    }
    report["fine_robust"] = summarize_fine_robust(
        report["fine_sensitivity"],
        confidence=robust_cfg.get("confidence", 0.95),
        limits=robust_limits,
        required=bool(robust_cfg.get("require", False)),
    )
    from .fine_gate import records as robust_records

    report["robust_failures"] = robust_records(result)
    if fine_cfg and fine_cfg.get("require"):
        from .fine_require import missing as missing_fine

        report["missing"].extend(
            missing_fine(
                report["fine_charge"],
                report["fine_projection"],
                report["fine_effects"],
            )
        )
    if report["fine_charge"]["enabled"]:
        report["attribution"] = build_attribution(result, report)
    from .evidence_api import normalize

    report["evidence_contract"] = normalize(report)
    report["freeze"] = freeze(report)
    # Kept outside dataclass fields so legacy equality, asdict and signatures stay stable.
    object.__setattr__(result, "pricing", report)
    if report["missing"]:
        raise Missing(report)
    return result


def observe(fn, args, kw, policy, source):
    if active.get() is not None:
        return fn(*args, **kw)
    from .integration import _policy, Integration

    experiment = kw.get("experiment")
    legacy = marker = None
    if policy and isinstance(experiment, dict) and "experts" in experiment:
        if policy.routing:
            raise ValueError("only one expert routing policy may own the phase")
        old = experiment["experts"]
        if (
            isinstance(old, dict)
            and not old.get("cold")
            and set(experiment) == {"experts"}
        ):
            legacy = dict(old)
            legacy.pop("cold", None)
            legacy.setdefault("phase", "prefill")
            legacy.setdefault("repeat", False)
            fields = {
                k: v if v is not None else False
                for k, v in vars(policy).items()
                if not k.startswith("_")
            }
            fields["routing"] = legacy
            policy = Integration(**fields)
            marker = _policy.set(policy)
            kw = {k: v for k, v in kw.items() if k != "experiment"}
    audit = dict(workers={}, resources={}, service=set())
    token = active.set(audit)
    try:
        if (
            policy
            and isinstance(kw.get("experiment"), dict)
            and any(
                kw.get(k) is not None
                for k in ("requests", "pd", "traffic", "prefix_cache", "agent")
            )
        ):
            from .dynamic import lower

            kw, lowered = lower(kw, policy, audit)
            if lowered is not policy:
                policy = lowered
                marker = _policy.set(policy)
        if policy and policy.contract:
            from ifsim.validation.contracts import traced

            kw = traced(kw)
        if kw.get("requests") is not None:
            from ifsim.model.inputs import prepare

            kw = prepare(kw, policy, audit)
        result = fn(*args, **kw)
        if policy and policy.ledger and hasattr(result, "plan"):
            from ifsim.execution_engine.ownership import attach

            attach(result, kw, policy.ledger)
        if policy and policy.contract and hasattr(result, "plan"):
            from ifsim.validation.contracts import attach as certify_path

            if certify_path(result, kw, policy.contract):
                applied("contract")
        result = finish(result, policy, source, audit, kw)
        fine_cfg = (
            policy.sensitivity.get("fine_charge")
            if policy and isinstance(policy.sensitivity, dict)
            else None
        )
        if (
            isinstance(fine_cfg, dict)
            and fine_cfg.get("apply")
            and fine_cfg.get("event_replay")
            and getattr(result, "traffic", None) is not None
            and result.pricing.get("fine_charge", {}).get("enabled")
        ):
            charge = result.pricing["fine_charge"]
            overhead = {
                "prefill_ms": charge.get("prefill_ms", 0.0),
                "decode_ms": charge.get("decode_ms", 0.0),
            }
            baseline = result
            from ifsim.serving.traffic import fine_event_overhead

            fine_marker = fine_event_overhead.set(overhead)
            charge_marker = event_charge_applied.set(True)
            try:
                replayed = fn(*args, **kw)
                replayed = finish(replayed, policy, source, audit, kw)
            finally:
                event_charge_applied.reset(charge_marker)
                fine_event_overhead.reset(fine_marker)
            def elapsed(value):
                metrics = getattr(value, "metrics", {}) or {}
                if isinstance(metrics.get("elapsed_ms"), (int, float)):
                    return metrics["elapsed_ms"]
                return max(
                    (run.get("end_ms", 0.0) for run in metrics.get("runs", ())),
                    default=None,
                )

            replayed.pricing["fine_event_replay"] = dict(
                enabled=True,
                overhead=overhead,
                baseline_elapsed_ms=elapsed(baseline),
                replayed_elapsed_ms=elapsed(replayed),
                baseline_good_qps=baseline.metrics.get("good_qps"),
                replayed_good_qps=replayed.metrics.get("good_qps"),
                source="event_level_theoretical_replay",
            )
            replayed.pricing["evidence_contract"]["fine_event_replay"] = replayed.pricing[
                "fine_event_replay"
            ]
            from .fine_search import summarize as summarize_replayed_search

            replayed.pricing["fine_search"] = summarize_replayed_search(
                replayed, kw, replayed.pricing
            )
            replayed.pricing["evidence_contract"]["fine_search"] = replayed.pricing[
                "fine_search"
            ]
            result = replayed
        if legacy and hasattr(result, "extensions") and "routing" in result.extensions:
            from ifsim.operators.routing import summarize

            blocks = result.extensions["routing"]["blocks"]
            first = [
                r
                for r in blocks
                if r["layer"] == blocks[0]["layer"] and r["step"] == blocks[0]["step"]
            ]
            report = summarize(first)
            report.update(
                capacity=first[0]["capacity"],
                rows=list(map(sum, zip(*(r["rank_rows"] for r in first)))),
                remote=sum(
                    v
                    for r in first
                    for i, row in enumerate(r["flow"])
                    for j, v in enumerate(row)
                    if i != j
                ),
                replica_bytes=sum(
                    {r["layer"]: r["replica_bytes"] for r in blocks}.values()
                ),
                integrated=True,
            )
            result.extensions["experts"] = report
        return result
    finally:
        active.reset(token)
        if marker is not None:
            _policy.reset(marker)
