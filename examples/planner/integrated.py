"""Pure analytical examples. Install IFSim and run this file from the repository."""

import argparse
import csv
import json
from pathlib import Path

import ifsim as s

ARTIFACTS = Path(__file__).resolve().parent
FORMATS = ("bf16", "fp8", "int8", "int4", "nvfp4")
WORKLOAD = dict(
    prompt=8192,
    output=1024,
    kv_dtype="bf16",
    prefill_chunk_size=8192,
    max_num_batched_tokens=16384,
)
LIMITS = dict(max_ttft_ms=2000, max_tpot_ms=30)


def demo():
    model = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
    cfg = dict(trace=True, kernel_us=0.2, host=dict(schedule_us=10, detokenize_us=2))
    x = s.analyze(
        model,
        prompt=16,
        output=4,
        exact_decode=True,
        integrated=cfg,
        theory=dict(verification=dict(strict=True)),
    )
    log = []
    rows = s.search(
        model,
        1,
        prompt=16,
        output=4,
        batches=[1, 2],
        integrated=cfg,
        max_ttft_ms=1,
        max_tpot_ms=1,
        certify=dict(
            plans=[{}],
            multiple=2,
            keep=1,
            log=log,
            variants={
                "normal": {},
                "slow_cpu": dict(integrated=dict(host=dict(schedule_us=2000))),
            },
        ),
    )
    return dict(
        pricing=x["pricing"],
        checks=x["prediction"]["extensions"]["theory"]["verification"]["checks"],
        selected=rows[0].metrics["certificate"]["worst"] if rows else None,
        log=log,
    )


def b200():
    return s.Model.from_hf(ARTIFACTS / "qwen3.8-27b")


def compare(quant):
    model = b200()
    output = {}
    for mode in (False, True):
        x = s.analyze(
            model,
            device=s.DEVICES["b200"],
            quant=quant,
            **WORKLOAD,
            integrated=mode,
            exact_decode=True,
            theory=dict(verification=dict(strict=True)),
        )
        r = x["prediction"]
        output["integrated" if mode else "legacy"] = dict(
            ttft_ms=r["ttft_ms"],
            tpot_ms=r["tpot_ms"],
            output_tps=r["output_tps"],
            intervals=len(r["decode_intervals"]),
            peak_gib=x["peak_gib"],
            **({"pricing": x["pricing"]["phases"]} if mode else {}),
        )
    return output


def sweep(quant, batches, legacy=False):
    variants = {q: dict(quant=q) for q in quant}
    if legacy:
        variants.update({q + "_legacy": dict(quant=q, integrated=False) for q in quant})
    log = []
    rows = s.search(
        b200(),
        1,
        device=s.DEVICES["b200"],
        **WORKLOAD,
        **LIMITS,
        batches=batches,
        objective="throughput",
        certify=dict(plans=[{}], multiple=10, variants=variants, keep=1, log=log),
    )
    return dict(
        model="qwen3.8-27b",
        device="b200",
        workload=WORKLOAD,
        limits=LIMITS,
        multiple=10,
        batches=list(batches),
        selected=rows[0].metrics["certificate"] if rows else None,
        log=log,
    )


def export_csv(data, destination):
    """A compact, ordered table for the SLO explorer. Keep rejected points."""
    fields = (
        "quant",
        "concurrency",
        "requests",
        "ttft_ms",
        "tpot_ms",
        "input_tps",
        "output_tps",
        "peak_gib",
        "status",
        "reasons",
    )
    with destination.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in sorted(
            data["log"], key=lambda r: (r["variant"], r["plan"]["batch"])
        ):
            score = row["cases"]["base"][0]
            c = row["plan"]["batch"]
            detail = {k: round(score[k], 8) if k in score else "" for k in fields[3:7]}
            w.writerow(
                dict(
                    quant=row["variant"],
                    concurrency=c,
                    requests=c * data["multiple"],
                    **detail,
                    peak_gib=round(score["peak_bytes"] / 2**30, 8)
                    if "peak_bytes" in score
                    else "",
                    status=row["status"],
                    reasons="|".join(row["reasons"]),
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--b200", action="store_true", help="Compare exact single-request timelines"
    )
    mode.add_argument(
        "--sweep", action="store_true", help="Certify closed-loop deployments"
    )
    parser.add_argument("--quant", choices=FORMATS, nargs="+", default=["bf16"])
    span = parser.add_mutually_exclusive_group()
    span.add_argument("--batches", type=int, nargs="+")
    span.add_argument(
        "--through", type=int, help="Test all concurrency levels from 1 to N"
    )
    parser.add_argument(
        "--legacy", action="store_true", help="Include the original policy in the sweep"
    )
    parser.add_argument("--save", type=Path, help="File for the complete JSON results")
    parser.add_argument(
        "--csv", type=Path, help="Compact sweep results with rejection reasons"
    )
    args = parser.parse_args()
    if args.csv and (
        not args.sweep or args.save and args.csv.resolve() == args.save.resolve()
    ):
        parser.error("--csv requires --sweep and a destination distinct from --save")
    if args.sweep:
        if args.through is not None and args.through < 1:
            parser.error("--through must be positive")
        batches = (
            list(range(1, args.through + 1)) if args.through else args.batches or [1, 2]
        )
        data = sweep(args.quant, batches, args.legacy)
        if args.csv:
            export_csv(data, args.csv)
    elif args.legacy or args.through is not None or args.batches:
        parser.error("batch and legacy options require --sweep")
    elif args.b200:
        data = {q: compare(q) for q in args.quant}
    else:
        data = demo()
    rendered = json.dumps(data, indent=2, allow_nan=False)
    if args.save:
        args.save.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
