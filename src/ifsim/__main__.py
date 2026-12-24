"""Run with python -m ifsim."""
import argparse
from dataclasses import asdict
import json

from .config import DEVICES, WIDTH, Device, Model, Plan
from .planner import GIB, predict, search
from .analysis import analyze, max_batch
from .theory import Topology


def main():
    parser = argparse.ArgumentParser(description="IFSim static inference planner")
    parser.add_argument("command", choices=["predict", "search", "analyze"])
    parser.add_argument("config", help="HF config.json or directory")
    parser.add_argument("--device", default="h100", help="a100, h100, h200 or device JSON")
    parser.add_argument("--dtype", choices=WIDTH, default="bf16")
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
    parser.add_argument("--routing", choices=["uniform", "maximum"], default="maximum")
    parser.add_argument("--exact-decode", action="store_true")
    parser.add_argument("--overlap", type=float, help="analyze only, scenario fraction in [0,1]")
    for name in ("tp", "pp", "dp", "ep", "batch"):
        parser.add_argument("--"+name, type=int)
    parser.add_argument("--cards", type=int)
    parser.add_argument("--batches", type=int, nargs="+")
    parser.add_argument("--max-ttft-ms", type=float)
    parser.add_argument("--max-tpot-ms", type=float)
    parser.add_argument("--objective", choices=["throughput", "latency"])
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    if a.overlap is not None and a.command != "analyze":
        parser.error("--overlap is a scenario for analyze only")
    try:
        model = Model.from_hf(a.config)
        device = DEVICES.get(a.device)
        if device is None:
            with open(a.device, encoding="utf-8-sig") as f:
                device = Device(**json.load(f))
        fabric = (a.per_node, a.node_gbs, a.gpu_gbs)
        if any(x is not None for x in fabric) and None in fabric:
            parser.error("provide --per-node, --node-gbs and --gpu-gbs together")
        options = dict(device=device, prompt=a.prompt, output=a.output, dtype=a.dtype,
                       kv_dtype=a.kv_dtype, reserve=a.reserve, block=a.block, prefix=a.prefix,
                       exact_decode=a.exact_decode, routing=a.routing,
                       topology=None if None in fabric else Topology(*fabric))
        fixed = [a.tp, a.pp, a.dp, a.ep, a.batch]
        if a.command == "search":
            if any(x is not None for x in fixed) or a.cards is None:
                parser.error("search requires --cards and uses --batches instead of fixed plan flags")
            if a.limit is not None and a.limit <= 0:
                parser.error("--limit must be positive")
            rows = search(model, a.cards, batches=a.batches or [1, 2, 4, 8, 16, 32, 64],
                          max_ttft_ms=a.max_ttft_ms, max_tpot_ms=a.max_tpot_ms,
                          objective=a.objective or "throughput", **options)[:a.limit or 5]
        else:
            if any(x is not None for x in (a.cards, a.batches, a.max_ttft_ms,
                                           a.max_tpot_ms, a.objective, a.limit)):
                parser.error("use search for card budgets, constraints and ranking")
            plan = Plan(*(1 if x is None else x for x in fixed))
            if a.command == "analyze":
                report = analyze(model, plan, overlap_fraction=a.overlap or 0, **options)
                report["max_local_batch_capped_65536"] = max_batch(model, plan, **options)
                print(json.dumps(report, indent=2))
                return 0 if report["prediction"]["fits"] else 1
            rows = [predict(model, plan, **options)]
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if a.json:
        print(json.dumps([dict(asdict(r), peak_gib=r.peak.total/GIB,
                               requests=r.plan.requests, cards=r.plan.cards) for r in rows],
                         indent=2))
    elif not rows:
        print("No feasible plan. Check memory, context, batches and latency limits.")
    else:
        print("TP PP DP EP Batch Requests PeakGiB TTFT_ms TPOT_ms Output_tok/s Status")
        for r in rows:
            step = "-" if r.tpot_ms is None else f"{r.tpot_ms:.3f}"
            print(*vars(r.plan).values(), r.plan.requests, f"{r.peak.total/GIB:.2f}",
                  f"{r.ttft_ms:.2f}", step, f"{r.output_tps:.1f}", "OK" if r.fits else "OOM")
    return 0 if rows and rows[0].fits else 1


if __name__ == "__main__":
    raise SystemExit(main())
