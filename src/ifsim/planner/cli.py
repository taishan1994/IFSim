"""Run with python -m ifsim."""
import argparse
from dataclasses import asdict, replace
import json

from ifsim.operators.sparse import FUSION_MODES, LAYOUTS, SORTS
from ifsim.operators.moe import MoEConfig, PLACEMENTS
from ifsim.operators.attention import BACKENDS
from ifsim.distributed.context_layout import ALGORITHMS
from ifsim.hardware.device import DEVICES, WIDTH, Device
from ifsim.model.schema import Model
from ifsim.distributed.plan import Plan
from ifsim.hardware.execution import PROFILES, Scenario
from ifsim.serving.schedule import DEFAULT_MAX_NUM_BATCHED_TOKENS
from ifsim.planner import GIB, predict, search
from ifsim.serving.pd import ROUTES
from ifsim.validation.analysis import analyze, max_batch
from ifsim.distributed.topology import Topology
from ifsim.hardware.systems import ALIASES, SYSTEMS
from ifsim.operators.precision import PRESETS, policy


def main():
    parser = argparse.ArgumentParser(description="IFSim inference planner")
    parser.add_argument("command", choices=["predict", "search", "analyze"])
    parser.add_argument("config", help="HF config.json or directory")
    parser.add_argument("--device", default="h100", help=", ".join(sorted(DEVICES))+" or device JSON")
    parser.add_argument("--sliding-window", type=int, help="override visible tokens including current, 0 disables")
    parser.add_argument("--dsa-sort", choices=SORTS, default="presorted")
    parser.add_argument("--dsa-transaction-bytes", type=int, default=0)
    parser.add_argument("--dsa-gather-latency-ns", type=float, default=0)
    parser.add_argument("--dsa-gather-parallelism", type=int, default=1)
    parser.add_argument("--dsa-fusion-mode", choices=FUSION_MODES)
    parser.add_argument("--dsa-fusion-modes", choices=FUSION_MODES, nargs="+")
    parser.add_argument("--dsa-barrier-ns", type=float, default=0)
    parser.add_argument("--dsa-layout", choices=LAYOUTS, default="scattered")
    parser.add_argument("--dsa-sinks", type=int, default=4)
    parser.add_argument("--dsa-fusion", type=int, help="queries per sparse prefill CTA")
    parser.add_argument("--dsa-fusion-sizes", nargs="+", type=int, help="search query grouping sizes")
    parser.add_argument("--attention-backend", choices=BACKENDS, default="ideal")
    parser.add_argument("--attention-q-tile", type=int, default=64)
    parser.add_argument("--attention-kv-tile", type=int, default=64)
    parser.add_argument("--page-entry-bytes", type=int, default=4)
    parser.add_argument("--attention-saturation-ctas", type=int)
    parser.add_argument("--kv-splits", type=int, help="decode partitions for split_kv (default 4)")
    parser.add_argument("--kv-split-sizes", type=int, nargs="+", help="search candidate partition counts")
    parser.add_argument("--performance-model", choices=["ideal", "hardware_aware", "scenario"], default="ideal")
    parser.add_argument("--execution-profile", help="execution resource and tile JSON file")
    parser.add_argument("--kernel-details", action="store_true", help="include resource times and chosen GEMM tiles in JSON")
    for key in Scenario.__dataclass_fields__:
        parser.add_argument("--"+key.replace("_", "-"), type=float, help="explicit scenario parameter")
    parser.add_argument("--system-topology", choices=["node", "rack"])
    parser.add_argument("--dtype", choices=WIDTH, default="bf16")
    parser.add_argument("--quant", choices=PRESETS, help="scale-aware linear precision preset")
    parser.add_argument("--quant-mode", choices=["bandwidth", "fused", "separate"])
    parser.add_argument("--scale-layout", choices=["tensor", "channel", "group", "block"])
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--scale-bytes", type=int, choices=[1, 2, 4])
    parser.add_argument("--zero-point", action="store_true", default=None)
    parser.add_argument("--quant-override", action="append", default=[], metavar="[LAYER.]OP=PRESET")
    parser.add_argument("--kv-group-size", type=int)
    parser.add_argument("--conversion-tops", type=float, help="scalar-equivalent conversion throughput")
    parser.add_argument("--kv-dtype", choices=["fp16", "bf16", "int8", "fp8"], default="bf16")
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--reserve", type=float, default=2, help="GiB per device")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--per-node", type=int)
    parser.add_argument("--node-gbs", type=float)
    parser.add_argument("--gpu-gbs", type=float)
    parser.add_argument("--block", type=int, default=1)
    parser.add_argument("--prefix", type=int, default=0)
    parser.add_argument("--moe-model", choices=("legacy", "grouped"))
    parser.add_argument("--moe-hot-fraction", type=float)
    parser.add_argument("--moe-hot-schedule", nargs="+", type=float, help="hot fractions by EP round")
    parser.add_argument("--moe-hot-stride", type=int, help="rotate the hot expert IDs each round")
    parser.add_argument("--estimator", choices=("oracle", "fixed", "online"))
    parser.add_argument("--initial-output", type=int)
    parser.add_argument("--kv-lookahead", type=int, help="extra KV rows per streaming request")
    parser.add_argument("--quantile", type=float)
    parser.add_argument("--migration", choices=("off", "balance", "cost_aware"))
    parser.add_argument("--migration-policies", nargs="+", choices=("off", "balance", "cost_aware"))
    parser.add_argument("--dp-sizes", nargs="+", type=int)
    parser.add_argument("--dp-policy", choices=("round_robin", "least_loaded"))
    parser.add_argument("--dp-policies", nargs="+", choices=("round_robin", "least_loaded"))
    parser.add_argument("--dp-migration", choices=("off", "balance", "cost_aware"))
    parser.add_argument("--dp-migration-policies", nargs="+", choices=("off", "balance", "cost_aware"))
    parser.add_argument("--cta-schedule", action="store_true", default=None)
    parser.add_argument("--sm-preemption", choices=("off", "drain", "suspend"))
    parser.add_argument("--sm-preemption-modes", nargs="+", choices=("off", "drain", "suspend"))
    parser.add_argument("--preempt-op")
    parser.add_argument("--preempt-layer", type=int)
    parser.add_argument("--preempt-phase", choices=("all", "prefill", "decode"))
    parser.add_argument("--preempt-sm-counts", type=int, nargs="+")
    parser.add_argument("--graph-pool", choices=("off", "private", "shared"))
    parser.add_argument("--graph-pools", nargs="+", choices=("off", "private", "shared"))
    for flag in ("register-unit", "shared-unit", "attention-threads", "attention-registers",
                 "preempt-sms", "pool-alignment", "graph-extra-bytes"):
        parser.add_argument("--"+flag, type=int)
    for flag in ("preempt-at-us", "preempt-duration-us", "switch-us"):
        parser.add_argument("--"+flag, type=float)
    parser.add_argument("--graph-scope", choices=("all", "decode"))
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction)
    parser.add_argument("--cuda-graph-modes", nargs="+", choices=("on", "off"))
    parser.add_argument("--kernel-trace", action="store_true", default=None)
    parser.add_argument("--arbitration", choices=("round", "kernel"))
    parser.add_argument("--arbitrations", nargs="+", choices=("round", "kernel"))
    parser.add_argument("--priority", choices=("fair", "copy_first", "compute_first"))
    parser.add_argument("--priorities", nargs="+", choices=("fair", "copy_first", "compute_first"))
    parser.add_argument("--copy-streams", type=int)
    parser.add_argument("--dma-engines", type=int)
    parser.add_argument("--copy-stream-counts", nargs="+", type=int)
    parser.add_argument("--dma-engine-counts", nargs="+", type=int)
    parser.add_argument("--launch-us", type=float)
    parser.add_argument("--capture-us", type=float)
    parser.add_argument("--replay-us", type=float)
    parser.add_argument("--max-inflight", type=int)
    parser.add_argument("--inflight-limits", nargs="+", type=int)
    parser.add_argument("--dma-policy", choices=("fifo", "fair", "joint", "kernel"))
    parser.add_argument("--contention", choices=("none", "hbm", "full"))
    parser.add_argument("--contention-modes", nargs="+", choices=("none", "hbm", "full"))
    parser.add_argument("--copy-overlap", type=float)
    parser.add_argument("--copy-overlaps", nargs="+", type=float)
    parser.add_argument("--startup-us", type=float)
    parser.add_argument("--cooldown", type=int)
    parser.add_argument("--min-gain-ms", type=float)
    parser.add_argument("--ep-policy", choices=("round_robin", "least_loaded"))
    parser.add_argument("--ep-sizes", type=int, nargs="+", help="EP group sizes for search")
    parser.add_argument("--ep-policies", nargs="+", choices=("round_robin", "least_loaded"))
    parser.add_argument("--moe-placement", choices=PLACEMENTS)
    parser.add_argument("--moe-placements", choices=PLACEMENTS, nargs="+")
    parser.add_argument("--moe-chunks", type=int)
    parser.add_argument("--moe-chunk-counts", type=int, nargs="+")
    parser.add_argument("--moe-overlap", type=float)
    parser.add_argument("--moe-startup-us", type=float)
    parser.add_argument("--routing", choices=["uniform", "maximum"], default="maximum")
    parser.add_argument("--exact-decode", action="store_true")
    parser.add_argument("--chunk", "--gdn-chunk-size", type=int, default=64, help="GDN kernel length")
    parser.add_argument("--prefill-chunk-size", type=int, help="per-request model chunk")
    parser.add_argument("--slo-scope",choices=["pooled","per_seed"],help="open traffic search aggregation")
    parser.add_argument("--review-decode",action="store_true")
    parser.add_argument("--token-slo",help="JSON object of token limits")
    parser.add_argument("--holdout-seeds",type=int,nargs="+")
    parser.add_argument("--frontier",help="scenario envelope JSON file for search")
    parser.add_argument("--certificate-log",help="Write accepted and rejected candidates as a JSON array")
    parser.add_argument("--certify",help="Exhaustive integrated search grid JSON file")
    parser.add_argument("--integrated",action="store_true",help="Use integrated end-to-end pricing")
    parser.add_argument("--integrated-config",help="Integrated pricing JSON settings")
    parser.add_argument("--experiment",help="Planner experiment JSON file")
    parser.add_argument("--traffic",help="open-loop TrafficConfig JSON file")
    parser.add_argument("--qps-values",type=float,nargs="+")
    parser.add_argument("--replica-limits",type=int,nargs="+")
    parser.add_argument("--max-cost-per-request",type=float)
    parser.add_argument("--agent", help="seeded AgentConfig JSON file")
    parser.add_argument("--task-tail-bound", choices=["estimate", "upper95"])
    parser.add_argument("--task-concurrencies", type=int, nargs="+")
    parser.add_argument("--max-task-p95-ms", type=float)
    parser.add_argument("--max-task-p99-ms", type=float)
    parser.add_argument("--min-task-success", type=float)
    parser.add_argument("--prefix-cache", help="prefix cache configuration JSON object")
    parser.add_argument("--cache-configs", help="JSON array of prefix cache search candidates")
    parser.add_argument("--min-cache-hit-rate", type=float)
    parser.add_argument("--max-cache-hbm-bytes", type=int)
    parser.add_argument("--pd", help="heterogeneous P/D pool configuration JSON file")
    parser.add_argument("--pd-prefill-batches", type=int, nargs="+")
    parser.add_argument("--pd-prefill-plans", nargs="+", help="P instance Plan JSON files")
    parser.add_argument("--pool-policies",help="JSON array of RolePool policies")
    parser.add_argument("--pd-routings", choices=ROUTES, nargs="+")
    parser.add_argument("--pd-concurrencies", type=int, nargs="+", help="closed-loop client counts for PD search")
    parser.add_argument("--kv-sources", nargs="+", help="search source Plan JSON files")
    parser.add_argument("--kv-source", help="JSON file with source Plan dimensions for cached tokens")
    parser.add_argument("--reshard-startup-us", type=float, default=0.)
    parser.add_argument("--cached-tokens", type=int, default=0)
    parser.add_argument("--decode-batch", type=int, default=0)
    parser.add_argument("--decode-history", type=int, default=0)
    parser.add_argument("--decode-steps", type=int, help="remaining steps of the ongoing cohort")
    parser.add_argument("--max-num-batched-tokens", type=int, default=DEFAULT_MAX_NUM_BATCHED_TOKENS,
                        help="total prefill + decode tokens per replica per step (default: %(default)s)")
    parser.add_argument("--closed-loop", action="store_true", help="submit a replacement per completed request")
    parser.add_argument("--chunk-sizes", nargs="+", type=int, help="search candidate model chunks")
    parser.add_argument("--max-mixed-ms", type=float)
    parser.add_argument("--chunk-report", action="store_true")
    parser.add_argument("--logits-to-keep", type=int, default=1, help="prefill rows per request, 0 for all")
    parser.add_argument("--gather-logits", action="store_true")
    parser.add_argument("--detailed", action="store_true")
    parser.add_argument("--unfused-swiglu", action="store_true")
    parser.add_argument("--overlap", type=float, help="analyze only, scenario fraction in [0,1]")
    for name in ("tp", "pp", "dp", "ep", "batch", "cp", "pcp", "dcp"):
        parser.add_argument("--"+name, type=int)
    parser.add_argument("--rank-order", choices=("tp_first", "cp_first"))
    parser.add_argument("--rank-orders", nargs="+", choices=("tp_first", "cp_first"))
    for name in ("tp", "pp", "cp", "pcp", "dcp"):
        parser.add_argument("--"+name+"-sizes", type=int, nargs="+")
    parser.add_argument("--cp-chunk-sizes", nargs="+", type=int)
    parser.add_argument("--cp-algorithm", choices=ALGORITHMS)
    parser.add_argument("--cp-algorithms", choices=ALGORITHMS, nargs="+")
    parser.add_argument("--ring-overlap", type=float)
    parser.add_argument("--ring-overlaps", type=float, nargs="+")
    parser.add_argument("--cards", type=int)
    parser.add_argument("--batches", type=int, nargs="+")
    parser.add_argument("--max-ttft-ms", type=float)
    parser.add_argument("--max-tpot-ms", type=float)
    parser.add_argument("--objective", choices=["throughput", "latency", "goodput", "task_goodput", "task_latency", "task_cost", "task_concurrency", "concurrency", "sustainable_qps", "cost"])
    parser.add_argument("--max-task-ms", type=float)
    parser.add_argument("--max-cost-per-task", type=float)
    parser.add_argument("--min-task-goodput", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--requests", help="JSON arrival trace, batch sets per-replica slots")
    parser.add_argument("--scheduling-policy", choices=["fcfs", "priority"], default="fcfs")
    parser.add_argument("--preemption", choices=["none", "recompute"], default="recompute")
    parser.add_argument("--target-ttft-ms", type=float,
                        help="protect first-token deadlines from arrival; search rejects misses")
    parser.add_argument("--target-tpot-ms", type=float,
                        help="adapt continuous chunks to an inter-token deadline; search rejects misses")
    parser.add_argument("--max-cache-pages", type=int)
    a = parser.parse_args()
    if a.overlap is not None and a.command != "analyze":
        parser.error("--overlap is a scenario for analyze only")
    try:
        model = Model.from_hf(a.config)
        device = DEVICES.get(a.device)
        if device is None:
            with open(a.device, encoding="utf-8-sig") as f:
                device = Device(**json.load(f))
        profile = None
        if a.execution_profile:
            with open(a.execution_profile, encoding="utf-8-sig") as f:
                profile = json.load(f)
            if not isinstance(profile, dict):
                parser.error("execution profile must be a JSON object")
        elif a.performance_model != "ideal" and not a.pd:
            profile = PROFILES.get(ALIASES.get(a.device, a.device))
        factors = {k: getattr(a, k) for k in Scenario.__dataclass_fields__ if getattr(a, k) is not None}
        if a.conversion_tops is not None:
            device = replace(device, conversion=a.conversion_tops)
        fabric = (a.per_node, a.node_gbs, a.gpu_gbs)
        if any(x is not None for x in fabric) and None in fabric:
            parser.error("provide --per-node, --node-gbs and --gpu-gbs together")
        opts = dict(mode=a.quant_mode, layout=a.scale_layout, group_size=a.group_size,
                    block_size=a.block_size, scale_bytes=a.scale_bytes, zero_point=a.zero_point)
        opts = {k: v for k, v in opts.items() if v is not None}
        if a.dtype == "nvfp4" and not a.quant:
            a.quant, a.dtype = "nvfp4", "bf16"
        if opts and not a.quant:
            parser.error("quantization flags require --quant")
        quant = replace(policy(a.quant), **opts) if a.quant else None
        overrides = {}
        for value in a.quant_override:
            key, sep, precision = value.partition("=")
            if not sep or not key or key in overrides:
                parser.error("expected unique [LAYER.]OP=PRESET")
            overrides[key] = policy(precision)
        options = dict(device=device, prompt=a.prompt, output=a.output, dtype=a.dtype,
                       quant=quant, quant_overrides=overrides, kv_group_size=a.kv_group_size,
                       kv_dtype=a.kv_dtype, reserve=a.reserve, block=a.block, prefix=a.prefix,
                       exact_decode=a.exact_decode, routing=a.routing, chunk=a.chunk,
                       prefill_chunk_size=a.prefill_chunk_size, cached_tokens=a.cached_tokens,
                       decode_batch=a.decode_batch, decode_history=a.decode_history, decode_steps=a.decode_steps,
                       max_num_batched_tokens=a.max_num_batched_tokens, closed_loop=a.closed_loop,
                       logits_to_keep=a.logits_to_keep, gather_logits=a.gather_logits,
                       detailed=a.detailed, fused_swiglu=not a.unfused_swiglu,
                       topology=None if None in fabric else Topology(*fabric))
        moe_opts = {k: getattr(a, "moe_"+k) for k in MoEConfig.__dataclass_fields__
                    if getattr(a, "moe_"+k) is not None}
        grouped = bool(a.moe_model == "grouped" or moe_opts or a.moe_placements or a.moe_chunk_counts)
        if grouped:
            if (a.moe_model == "legacy" or (a.moe_placements and a.moe_placement)
                    or (a.moe_chunk_counts and a.moe_chunks is not None)):
                parser.error("conflicting MoE mode or search options")
            options["moe"] = MoEConfig(**moe_opts)
        options.update(dsa_sort=a.dsa_sort, dsa_transaction_bytes=a.dsa_transaction_bytes,
                       dsa_gather_latency_ns=a.dsa_gather_latency_ns,
                       dsa_gather_parallelism=a.dsa_gather_parallelism, dsa_barrier_ns=a.dsa_barrier_ns)
        def read_source(path):
            with open(path, encoding="utf-8-sig") as f:
                return Plan(**json.load(f))

        if a.review_decode:
            options["review_decode"]=True
        if a.token_slo:
            options["token_slo"]=json.loads(a.token_slo)
            if not isinstance(options["token_slo"],dict):
                parser.error("--token-slo needs a JSON object")
        if a.holdout_seeds:
            if a.command!="search" or not a.traffic:
                parser.error("--holdout-seeds requires search with --traffic")
            options["holdout_seeds"]=a.holdout_seeds
        if a.frontier:
            if a.command!="search":
                parser.error("--frontier requires search")
            with open(a.frontier,encoding="utf-8-sig") as f:
                options["frontier"]=json.load(f)
        if a.certificate_log and not a.certify:
            parser.error("--certificate-log requires --certify")
        if a.certify:
            if a.command!="search":
                parser.error("--certify requires search")
            with open(a.certify,encoding="utf-8-sig") as f:
                options["certify"]=json.load(f)
            if not isinstance(options["certify"],dict):
                parser.error("--certify expects a JSON object")
            options["certify"].setdefault("keep",a.limit or 5)
            if a.certificate_log:
                from pathlib import Path
                destination = Path(a.certificate_log)
                if destination.resolve()==Path(a.certify).resolve():
                    parser.error("--certificate-log must be distinct from --certify")
                options["certify"]["log"]=[]
        if a.integrated:
            options['integrated']=True
        if a.integrated_config:
            with open(a.integrated_config,encoding='utf-8-sig') as file:
                options['integrated']=json.load(file)
        if a.experiment:
            with open(a.experiment,encoding="utf-8-sig") as f:
                options["experiment"]=json.load(f)
        if a.pool_policies:
            if a.command != "search" or not (a.traffic and a.pd):
                parser.error("--pool-policies requires search --traffic --pd")
            with open(a.pool_policies,encoding="utf-8-sig") as f:
                options["pool_policies"]=json.load(f)
        if a.traffic:
            with open(a.traffic,encoding="utf-8-sig") as f:
                options["traffic"]=json.load(f)
            if not isinstance(options["traffic"],dict):
                parser.error("--traffic expects an object")
        if a.slo_scope:
            if a.command!="search" or not a.traffic:
                parser.error("--slo-scope requires search --traffic")
            options["traffic"]["slo_scope"]=a.slo_scope
        for key in ("qps_values","replica_limits","max_cost_per_request"):
            if getattr(a,key) is not None:
                if a.command!="search" or not a.traffic:
                    parser.error("traffic search options require search --traffic")
                options[key]=getattr(a,key)
        if a.agent:
            with open(a.agent, encoding="utf-8-sig") as f:
                options["agent"] = json.load(f)
            if not isinstance(options["agent"],dict):
                parser.error("--agent expects an object")
        for key in ("max_task_ms","max_cost_per_task","min_task_goodput","max_task_p95_ms",
                    "max_task_p99_ms","min_task_success","task_concurrencies","task_tail_bound"):
            if getattr(a,key) is not None:
                if a.command != "search" or not (a.prefix_cache or a.cache_configs or a.traffic):
                    parser.error("task constraints require cache or traffic search")
                options[key] = getattr(a,key)
        if a.prefix_cache:
            with open(a.prefix_cache, encoding="utf-8-sig") as f:
                options["prefix_cache"] = json.load(f)
            if not isinstance(options["prefix_cache"], dict):
                parser.error("--prefix-cache expects a JSON object")
        if a.cache_configs is not None or a.min_cache_hit_rate is not None or a.max_cache_hbm_bytes is not None:
            if a.command != "search":
                parser.error("cache sweep and hit targets require search")
            if a.cache_configs:
                with open(a.cache_configs, encoding="utf-8-sig") as f:
                    options["cache_configs"] = json.load(f)
                if not isinstance(options["cache_configs"], list):
                    parser.error("--cache-configs expects an array")
            options["min_cache_hit_rate"] = a.min_cache_hit_rate
            options["max_cache_hbm_bytes"] = a.max_cache_hbm_bytes
        if a.pd:
            with open(a.pd, encoding="utf-8-sig") as f:
                options["pd"] = json.load(f)
            if not isinstance(options["pd"], dict):
                parser.error("--pd expects a JSON object")
        if (a.pd_concurrencies or a.pd_prefill_batches or a.pd_prefill_plans or a.pd_routings or (a.objective == "goodput" and not a.traffic and not a.certify)) and (
                not (a.pd or a.prefix_cache or a.cache_configs) or a.command != "search"):
            parser.error("PD search options require search --pd")
        if a.pd_prefill_batches and a.pd_prefill_plans:
            parser.error("choose either --pd-prefill-batches or --pd-prefill-plans")
        if a.pd_prefill_batches:
            base = Plan(**options["pd"].get("prefill_plan", {}))
            options["pd_prefill_plans"] = [replace(base, batch=b) for b in a.pd_prefill_batches]
        if a.pd_prefill_plans:
            options["pd_prefill_plans"] = [read_source(path) for path in a.pd_prefill_plans]
        if a.pd_routings:
            options["pd_routings"] = a.pd_routings
        if a.kv_source:
            options["kv_source"] = read_source(a.kv_source)
        if a.kv_sources:
            if a.command != "search":
                parser.error("--kv-sources requires search")
            options["kv_sources"] = [read_source(path) for path in a.kv_sources]
        options["reshard_startup_us"] = a.reshard_startup_us
        if a.dsa_fusion_mode:
            options["dsa_fusion_mode"] = a.dsa_fusion_mode
        if a.dsa_fusion is not None:
            options["dsa_fusion"] = a.dsa_fusion
        options.update(sliding_window=a.sliding_window, dsa_sinks=a.dsa_sinks,
                       dsa_layout=a.dsa_layout, attention_backend=a.attention_backend, attention_q_tile=a.attention_q_tile,
                       attention_kv_tile=a.attention_kv_tile, kv_splits=a.kv_splits,
                       page_entry_bytes=a.page_entry_bytes, attention_saturation_ctas=a.attention_saturation_ctas)
        options.update(performance_model=a.performance_model, execution_profile=profile,
                       scenario=factors or None, kernel_details=a.kernel_details)
        options.update(scheduling_policy=a.scheduling_policy, preemption=a.preemption,
                       max_cache_pages=a.max_cache_pages, target_tpot_ms=a.target_tpot_ms,
                       target_ttft_ms=a.target_ttft_ms)
        serving = {k: getattr(a, k) for k in ("estimator", "initial_output", "kv_lookahead", "quantile",
                   "migration", "dp_policy", "dp_migration", "copy_overlap", "max_inflight", "contention", "dma_policy", "startup_us", "cooldown", "min_gain_ms") if getattr(a, k) is not None}
        if serving:
            options["serving"] = serving
        cuda = {k: getattr(a, k) for k in ("cuda_graph", "graph_scope", "copy_streams", "dma_engines", "kernel_trace",
                "cta_schedule", "sm_preemption", "preempt_op", "preempt_layer", "preempt_phase", "preempt_sms", "preempt_at_us", "preempt_duration_us",
                "switch_us", "register_unit", "shared_unit", "attention_threads", "attention_registers",
                "graph_pool", "pool_alignment", "graph_extra_bytes", "launch_us", "capture_us", "replay_us", "arbitration", "priority") if getattr(a, k) is not None}
        if cuda:
            options["cuda"] = cuda
        if a.ep_policy:
            options["ep_policy"] = a.ep_policy
        if a.requests:
            if a.moe_model == "legacy":
                if (a.ep or 1) > 1 or any(n != 1 for n in a.ep_sizes or []):
                    parser.error("multi-EP replay requires grouped MoE")
                if a.command == "search":
                    a.ep_sizes = [1]
            with open(a.requests, encoding="utf-8-sig") as f:
                options["requests"] = json.load(f)
            if not isinstance(options["requests"], list):
                parser.error("expected a JSON array of requests")
        if a.system_topology:
            system = SYSTEMS.get(ALIASES.get(a.device, a.device))
            if system is None or options["topology"] is not None:
                parser.error("system topology needs a built-in device without manual fabric flags")
            cards = a.cards or (a.tp or 1)*(a.pp or 1)*(a.dp or 1)*(a.ep or 1)*(a.cp or 1)*(a.pcp or 1)
            if a.system_topology == "node" and system.per_rack and cards > system.per_rack:
                parser.error("use --system-topology rack for cross-rack plans")
            options["topology"] = system.topology(rack=a.system_topology == "rack")
        if a.rank_order:
            if not options["topology"] or a.rank_orders:
                parser.error("--rank-order needs topology and no --rank-orders")
            options["topology"] = replace(options["topology"], rank_order=a.rank_order)
        for key in ("cp_algorithm", "ring_overlap", "cp_chunk_sizes"):
            if getattr(a, key) is not None:
                options[key] = getattr(a, key)
        fixed = [a.tp, a.pp, a.dp, a.ep, a.batch, a.cp, a.pcp, a.dcp]
        if a.command == "search":
            if any(x is not None for x in fixed) or a.cards is None:
                parser.error("search requires --cards and uses --batches instead of fixed plan flags")
            if a.limit is not None and a.limit <= 0:
                parser.error("--limit must be positive")
            rows = search(model, a.cards, batches=a.batches or [1, 2, 4, 8, 16, 32, 64],
                          max_ttft_ms=a.max_ttft_ms, max_tpot_ms=a.max_tpot_ms,
                          max_mixed_ms=a.max_mixed_ms, pd_concurrencies=a.pd_concurrencies, chunk_sizes=a.chunk_sizes, kv_split_sizes=a.kv_split_sizes,
                          dsa_fusion_sizes=a.dsa_fusion_sizes, dsa_fusion_modes=a.dsa_fusion_modes,
                          moe_chunk_counts=a.moe_chunk_counts, moe_placements=a.moe_placements, ep_policies=a.ep_policies, ep_sizes=a.ep_sizes, migration_policies=a.migration_policies,
                          tp_sizes=a.tp_sizes, pp_sizes=a.pp_sizes, rank_orders=a.rank_orders,
                          cp_algorithms=a.cp_algorithms, ring_overlaps=a.ring_overlaps,
                          cp_sizes=a.cp_sizes, pcp_sizes=a.pcp_sizes, dcp_sizes=a.dcp_sizes,
                          dp_sizes=a.dp_sizes, dp_policies=a.dp_policies, dp_migration_policies=a.dp_migration_policies, copy_overlaps=a.copy_overlaps,
                          cuda_graph_modes=[v == "on" for v in a.cuda_graph_modes] if a.cuda_graph_modes else None,
                          graph_pools=a.graph_pools, sm_preemption_modes=a.sm_preemption_modes,
                          preempt_sm_counts=a.preempt_sm_counts, copy_stream_counts=a.copy_stream_counts, dma_engine_counts=a.dma_engine_counts,
                          arbitrations=a.arbitrations, priorities=a.priorities,
                          inflight_limits=a.inflight_limits, contention_modes=a.contention_modes,
                          objective=a.objective or "throughput", **options)[:a.limit or 5]
            if a.certificate_log:
                destination.write_text(json.dumps(options["certify"]["log"],ensure_ascii=False,
                                                   indent=2,allow_nan=False)+"\n",encoding="utf-8")
        else:
            if any(x is not None for x in (a.cards, a.tp_sizes, a.pp_sizes, a.rank_orders, a.cp_algorithms, a.ring_overlaps, a.cp_sizes, a.pcp_sizes, a.dcp_sizes, a.batches, a.max_ttft_ms,
                                           a.max_tpot_ms, a.objective, a.limit, a.chunk_sizes, a.kv_split_sizes, a.dsa_fusion_sizes, a.dsa_fusion_modes, a.moe_chunk_counts, a.moe_placements, a.ep_policies, a.ep_sizes, a.migration_policies, a.dp_sizes, a.dp_policies, a.dp_migration_policies, a.copy_overlaps, a.inflight_limits, a.contention_modes, a.cuda_graph_modes,
                                           a.copy_stream_counts, a.dma_engine_counts, a.arbitrations, a.priorities, a.graph_pools, a.sm_preemption_modes, a.preempt_sm_counts, a.max_mixed_ms)):
                parser.error("use search for card budgets, constraints and ranking")
            plan = Plan(*(1 if x is None else x for x in fixed))
            if a.command == "analyze":
                report = analyze(model, plan, overlap_fraction=a.overlap or 0, **options)
                if not a.review_decode and not a.token_slo and not a.experiment and not a.traffic and not a.requests and not a.pd and not a.prefix_cache:
                    report["max_local_batch_capped_65536"] = max_batch(model, plan, **options)
                print(json.dumps(report, indent=2))
                return 0 if report["prediction"]["fits"] else 1
            rows = [predict(model, plan, **options)]
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if a.traffic or a.requests or a.pd or a.prefix_cache or a.cache_configs or (a.certify and rows and hasattr(rows[0],"metrics")):
        print(json.dumps([asdict(r) for r in rows], indent=2))
    elif a.certify or a.review_decode or a.token_slo or a.frontier or a.experiment or a.json or a.kv_sources or a.rank_orders or a.cp_algorithms or a.ring_overlaps or a.kernel_details or a.kernel_trace or a.cuda_graph_modes or a.graph_pools or a.sm_preemption_modes or a.preempt_sm_counts:
        print(json.dumps([dict(asdict(r), peak_gib=r.peak.total/GIB,
                               requests=r.plan.requests, cards=r.plan.cards) for r in rows],
                         indent=2))
    elif not rows:
        print("No feasible plan. Check memory, context, batches and latency limits.")
    else:
        show = a.chunk_report or a.prefill_chunk_size or a.chunk_sizes or a.decode_batch or any(len(r.chunk_report) > 1 for r in rows)
        context = any(r.plan.context_parallel for r in rows)
        print("TP PP DP EP Batch" + (" CP PCP DCP" if context else "") +
              " Requests PeakGiB TTFT_ms TPOT_ms Output_tok/s Status" +
              (" Chunk Rounds MixedMean_ms MixedMax_ms" if show else "") +
              (" KV_Splits" if a.attention_backend == "split_kv" else "") +
              (" DSA_Fusion" if a.dsa_fusion_sizes or a.dsa_fusion else "") +
              (" Fusion_Mode" if a.dsa_fusion_modes or a.dsa_fusion_mode else "") +
              (" MoE_Placement MoE_Chunks" if grouped else ""))
        for r in rows:
            step = "-" if r.tpot_ms is None else f"{r.tpot_ms:.3f}"
            p = r.plan
            print(p.tp, p.pp, p.dp, p.ep, p.batch, *([p.cp, p.pcp, p.dcp] if context else []),
                  p.requests, f"{r.peak.total/GIB:.2f}",
                  f"{r.ttft_ms:.2f}", step, f"{r.output_tps:.1f}", "OK" if r.fits else "OOM",
                  *([r.prefill_chunk_size or "auto", len(r.chunk_report),
                     f"{r.mixed_tpot_ms:.4f}" if r.mixed_tpot_ms else "-",
                     f"{r.mixed_max_ms:.4f}" if r.mixed_max_ms else "-"] if show else []),
                  *([r.execution["attention"]["splits"] or 4] if a.attention_backend == "split_kv" else []),
                  *([(r.execution or {}).get("attention", {}).get("dsa_fusion", 1)] if a.dsa_fusion_sizes or a.dsa_fusion else []),
                  *([(r.execution or {}).get("attention", {}).get("dsa_fusion_mode", "basic")] if a.dsa_fusion_modes or a.dsa_fusion_mode else []),
                  *([r.execution["moe"]["placement"], r.execution["moe"]["chunks"]] if grouped else []))
            if a.chunk_report:
                print("Round Query History DecodeBatch DecodeHistory Rows Logits Linear_ms Attention_ms Delta_ms Total_ms")
                for c in r.chunk_report:
                    print(*(c[k] for k in ("index", "query", "history", "decode_batch",
                                           "decode_history", "tokens", "logits_rows")),
                          *(f"{c[k]:.5f}" for k in ("linear_ms", "attention_ms", "delta_ms", "ms")))
    return 0 if rows and rows[0].fits else 1


if __name__ == "__main__":
    raise SystemExit(main())
