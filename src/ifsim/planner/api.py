"""Opt-in Planner extensions. Keep all legacy calls on their original paths."""

from dataclasses import replace
from functools import wraps

from ..validation.metrics import token_metrics
from .integration import scoped


def extended_predict(fn):
    @wraps(fn)
    def wrapped(model, plan=None, **options):
        from ifsim.distributed.plan import Plan

        plan = Plan() if plan is None else plan
        if "theory" in options:
            from .studies import attach
            theory = options.pop("theory")
            return attach(wrapped(model,plan,**options),model,options,theory)
        experiment = options.pop("experiment", None)
        from .integration import current
        policy = current()
        if policy and policy.host and isinstance(experiment, dict):
            host = policy.host
            old = experiment.get("output_path")
            if "host" in experiment or old is not None and (
                old.get("sample", True) and (host.feedback == "sync" or host.sample_us)
                or old.get("detokenize_tps") and host.detokenize_us
                or old.get("tokenize_tps") and host.tokenize_us
                or old.get("network_gbs") and host.wire
                or old.get("stream_tokens",1) > 1 and host.stream_tokens > 1
            ):
                raise ValueError("duplicate output service ownership")
        fine_event_replay = (
            policy
            and isinstance(policy.sensitivity, dict)
            and isinstance(policy.sensitivity.get("fine_charge"), dict)
            and policy.sensitivity["fine_charge"].get("event_replay")
        )
        use_fleet = policy and policy.elastic and options.get("traffic") is not None and all(
            options.get(k) is None for k in ("pd","prefix_cache","agent")
        ) and not fine_event_replay
        if use_fleet:
            open_experiment, experiment = experiment, None
        if (
            isinstance(experiment, dict)
            and isinstance(experiment.get("speculation"), dict)
            and "seeds" in experiment["speculation"]
        ):
            from ..validation.ensemble import ensemble

            return ensemble(wrapped, model, plan, options, experiment)
        review = options.pop("review_decode", False)
        audit = options.pop("_candidate_log", None)
        slo = options.pop("token_slo", None)
        static = all(
            options.get(k) is None
            for k in ("traffic", "requests", "pd", "prefix_cache", "agent")
        )
        if not static and isinstance(experiment, dict) and "architecture" in experiment:
            experiment = dict(experiment)
            config = experiment.pop("architecture")
            if (
                set(config) != {"layers"}
                or not config["layers"]
            ):
                raise ValueError(
                    "dynamic architecture requires explicit layers"
                )
            options["_layers"] = config["layers"]
            experiment = experiment or None
        if policy and policy.timeline and hasattr(options.get("requests"), "__iter__") and all(
                options.get(k) is None for k in ("pd", "agent", "traffic", "prefix_cache")):
            from ifsim.execution_engine.clock import bind
            experiment = bind(options, experiment, plan, policy.timeline)
        if (
            (options.get("requests") is not None or options.get("pd") is not None)
            and isinstance(experiment, dict)
            and "speculation" in experiment
        ):
            experiment = dict(experiment)
            spec = experiment.pop("speculation")
            if (
                not isinstance(spec, dict)
                or "k" not in spec
                or set(spec)
                - {
                    "k",
                    "heads",
                    "draft",
                    "draft_pool",
                    "tree",
                    "verify_kernel",
                    "tree_tile",
                    "width_model",
                    "nodes",
                    "tree_policy",
                    "seed",
                    "accepted",
                    "request_paths",
                    "acceptance",
                    "rollback_us",
                }
            ):
                raise ValueError(
                    "dynamic speculation requires k and a supported proposal configuration"
                )
            from ifsim.hardware.core import dimensions as check

            check(k=spec["k"], heads=spec.get("heads", 1))
            if "draft_pool" in spec and (
                "draft" not in spec or not isinstance(spec["draft_pool"], dict)
            ):
                raise ValueError("draft_pool requires draft and pool settings")
            if "draft" in spec and "heads" in spec:
                raise ValueError("choose draft or heads")
            options["_speculation"] = spec
            pipe = {
                "microbatch_size": plan.batch,
                "streaming": True,
                **experiment.get("pipeline", {}),
            }
            if not pipe["streaming"]:
                raise ValueError("dynamic speculation requires streaming")
            if options.get("pd") is not None or options.get("prefix_cache") is not None:
                if "pipeline" in experiment:
                    raise ValueError("PD uses pool pipeline settings")
                experiment = experiment or None
            else:
                experiment["pipeline"] = pipe
        if (
            options.get("requests") is not None
            and isinstance(experiment, dict)
            and set(experiment) == {"pipeline"}
            and "microbatch_size" in experiment["pipeline"]
            and set(experiment["pipeline"]) <= {"microbatch_size", "streaming"}
            and all(
                options.get(k) is None
                for k in ("traffic", "pd", "prefix_cache", "agent")
            )
        ):
            from ifsim.hardware.core import dimensions

            size = experiment["pipeline"]["microbatch_size"]
            dimensions(microbatch_size=size)
            cuda = options.get("cuda")
            if cuda and any(
                (cuda if isinstance(cuda, dict) else vars(cuda)).get(k)
                for k in (
                    ("kernel_trace",)
                    if experiment["pipeline"].get("streaming")
                    else ("kernel_trace", "copy_streams", "dma_engines")
                )
            ):
                raise ValueError(
                    "pipeline uses stage events instead of serial kernel replay"
                )
            streaming = experiment["pipeline"].get("streaming", False)
            if type(streaming) is not bool:
                raise ValueError("streaming must be boolean")
            options["_streaming"] = streaming
            options["_microbatch"] = size
            experiment = None
        if not static and isinstance(experiment, dict) and set(experiment) == {"graph"}:
            config = experiment["graph"]
            if not isinstance(config, dict) or set(config) - {
                "prefill",
                "decode",
                "mixed",
            }:
                raise ValueError("expected dynamic phase graphs")
            options["_round_graph"] = config
            experiment = None
        if experiment is not None and not static:
            raise ValueError("experiment requires static Planner inputs")
        assumptions = None
        if static and isinstance(experiment, dict) and "assumptions" in experiment:
            from ifsim.planner.assumptions import resolve

            experiment = dict(experiment)
            assumptions = resolve(options, experiment, **experiment.pop("assumptions"))
        if static and isinstance(experiment, dict) and "architecture" in experiment:
            options["_layers"] = experiment["architecture"].get("layers")
        if "pp_depths" in options:
            if not static and any(options.get(k) is not None for k in ("traffic","agent","pd","prefix_cache")):
                raise ValueError("pp_depths requires static or continuous input")
            options["_layers"]=dict(depths=tuple(options.pop("pp_depths")),layers=options.get("_layers"))
        if static and policy and policy.arena and policy.arena.leases:
            raise ValueError("wall-clock leases require streaming requests")
        if static and slo is not None:
            options["exact_decode"] = True
        if review:
            if not static:
                raise ValueError("review_decode requires static input")
            options["exact_decode"] = True
        def evaluate(inputs):
            x = fn(model, plan, **inputs)
            if experiment is not None:
                from ifsim.planner.engine import run

                x = run(x, model, inputs, experiment)
            return x

        def execute(inputs):
            cfg=current()
            if use_fleet:
                from ifsim.serving.fleet import simulate
                return simulate(model,plan,inputs,open_experiment,cfg)
            if cfg and cfg.host:
                from ifsim.serving.client import serve
                return serve(evaluate,plan,inputs,cfg.host)
            return evaluate(inputs)

        try:
            result = execute(options)
        except ValueError as exc:
            if audit is not None:
                audit[0].append({"plan": vars(plan), "reason": str(exc)})
            raise
        if review:
            approximate = execute(dict(options, exact_decode=False))
            window = options.get("sliding_window", model.window)
            if window is None:
                window = model.window
            prompt = options.get("prompt", 512)
            segments = []
            for i, gap in enumerate(result.decode_intervals, 1):
                length = prompt + i
                page = (length - 1) // options.get("block", 1)
                key = (
                    bool(window and length >= window),
                    page if options.get("attention_backend") == "paged" else None,
                )
                if not segments or key != segments[-1]["key"]:
                    segments.append({"key": key, "start": i, "steps": 0, "ms": 0.0})
                segments[-1]["steps"] += 1
                segments[-1]["ms"] += gap
            info = {
                "midpoint_ms": approximate.tpot_ms,
                "exact_ms": result.tpot_ms,
                "segments": segments,
                "relative_error": approximate.tpot_ms / result.tpot_ms - 1
                if result.tpot_ms
                else None,
            }
            result = replace(
                result, extensions={**result.extensions, "decode_review": info}
            )
            if audit is not None:
                log, limits = audit
                reason = "oom" if not result.fits else "accepted"
                for k, v in [
                    ("max_ttft_ms", result.ttft_ms),
                    ("max_tpot_ms", result.tpot_ms),
                    ("max_mixed_ms", result.mixed_max_ms),
                ]:
                    if (
                        limits.get(k) is not None
                        and (v or 0) > limits[k]
                        and result.fits
                    ):
                        reason = k
                        break
                log.append(dict(plan=vars(plan), reason=reason, **info))
        if assumptions is not None:
            seconds = (
                (
                    result.ttft_ms
                    + ((result.tpot_ms or 0) * (options.get("output", 128) - 1))
                )
                * plan.cards
                / (1000 * plan.requests)
            )
            assumptions["joules_per_watt_per_request"] = seconds
            result = replace(
                result, extensions={**result.extensions, "assumptions": assumptions}
            )
        if slo is None:
            return result
        if static:
            t = result.ttft_ms
            times = [t]
            for gap in result.decode_intervals:
                times.append(times[-1] + gap)
            if "client" in result.extensions:
                report = token_metrics(result.extensions["client"]["requests"],slo)
            elif "pipeline" in result.extensions:
                pp = result.extensions["pipeline"]
                report = token_metrics(
                    [
                        {"token_ms": row, "ttft_ms": row[0]}
                        for row, b in zip(
                            pp["token_ms"], pp.get("token_weights", pp["batches"])
                        )
                        for _ in range(b)
                    ],
                    slo,
                )
            else:
                report = token_metrics([{"token_ms": times, "ttft_ms": t}], slo)
            if (
                audit is not None
                and not report["met"]
                and audit[0][-1]["reason"] == "accepted"
            ):
                audit[0][-1]["reason"] = "token_slo"
            report["synchronous_requests"] = plan.requests
            return replace(result, extensions={**result.extensions, "tokens": report})
        rows = result.requests
        if getattr(result, "traffic", None):
            cfg = result.traffic
            rows = [r for r in rows if cfg.warmup_ms <= r["arrival_ms"] < cfg.horizon]
        report = token_metrics(rows, slo)
        if getattr(result, "traffic", None) and result.traffic.slo_scope == "per_seed":
            report["by_seed"] = {
                str(seed): token_metrics([x for x in rows if x["seed"] == seed], slo)
                for seed in result.traffic.seeds
            }
            report["met"] = all(x["met"] for x in report["by_seed"].values())
        if getattr(result,"traffic",None):
            cfg=result.traffic
            window=cfg.duration_ms*len(cfg.seeds)
            finished=[r for r in result.requests if r.get("status")=="completed"
                      and cfg.warmup_ms<=r["end_ms"]<cfg.horizon]
            report["window"]=dict(cohort="arrival",arrivals=len(rows),completed=len(finished),
                elapsed_ms=window,good_request_qps=1000*sum(bool(r.get("met")) for r in finished)/window,
                success_fraction=sum(bool(r.get("met")) for r in rows)/len(rows) if rows else None)
        result.metrics["tokens"] = report
        return result

    return scoped(wrapped, predict=True)


def extended_search(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if kwargs.get("objective")=="good_token_throughput" or "billing" in kwargs or any(isinstance(kwargs.get(k),dict) and "billing" in kwargs[k]
                                       for k in ("certify","capacity","refinement","frontier")):
            from .billing import unified_search
            return unified_search(args,kwargs)
        if "certify" in kwargs:
            from .certificate import certify
            return certify(*args,**kwargs)
        if "theory" in kwargs and not ("refinement" in kwargs or "capacity" in kwargs):
            from .studies import attach
            theory = kwargs.pop("theory")
            rows = wrapped(*args, **kwargs)
            model = args[0] if args else kwargs["model"]
            return [attach(row, model, kwargs, theory) for row in rows]
        if "capacity" in kwargs:
            from .capacity import capacity
            return capacity(*args,**kwargs)
        if "refinement" in kwargs:
            from .refine import refine
            return refine(*args,**kwargs)
        robust = kwargs.pop("frontier", None)
        if robust is not None:
            from ifsim.planner.frontier import frontier

            return frontier(wrapped, args, kwargs, **robust)
        holdout = kwargs.pop("holdout_seeds", None)
        if holdout is not None:
            from ifsim.serving.traffic import TrafficConfig

            train = kwargs.get("traffic")
            if isinstance(train, dict):
                train = TrafficConfig(**train)
            if not isinstance(train, TrafficConfig) or set(holdout) & set(train.seeds):
                raise ValueError(
                    "independent holdout seeds require traffic and disjoint seeds"
                )
            test = replace(train, seeds=tuple(holdout))
        log = kwargs.pop("candidate_log", None)
        if log is not None:
            if not isinstance(log, list):
                raise ValueError("candidate_log must be a list")
            kwargs.update(review_decode=True, _candidate_log=(log, dict(kwargs)))
        rows = fn(*args, **kwargs)
        if kwargs.get("token_slo") is not None:
            rows = [
                r
                for r in rows
                if getattr(r, "extensions", getattr(r, "metrics", {}))["tokens"]["met"]
            ]
        if holdout is not None:
            checks = wrapped(*args, **dict(kwargs, traffic=test))

            def key(row):
                return (
                    row.plan,
                    replace(row.traffic, seeds=(0,)),
                    repr(getattr(row, "pd", None)),
                    repr(row.metrics.get("cache")),
                    row.metrics.get("prefill_chunk_size"),
                )

            by_key = {key(row): row.metrics["search_metrics"] for row in checks}
            rows = [row for row in rows if key(row) in by_key]
            for row in rows:
                row.metrics["holdout"] = dict(
                    seeds=list(test.seeds), **by_key[key(row)]
                )
        return rows

    return scoped(wrapped)
