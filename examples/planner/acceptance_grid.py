"""Regenerate the 128-point v2.15 regression, using the public Planner only.

From a checkout with IFSim installed:
    python examples/planner/acceptance_grid.py --workers 3 --output build/b200-v215.csv
"""

import argparse
import csv
import gc
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from math import isclose
from pathlib import Path
import ifsim as s

if __package__:
    from .integrated import WORKLOAD, LIMITS, b200
else:
    from integrated import WORKLOAD, LIMITS, b200

MODES = ("ideal", "hardware_aware")
QUANT = ("bf16", "nvfp4")
AXES = tuple(product(QUANT, range(1, 33), MODES))
COLUMNS = ("ttft_ms", "tpot_ms", "input_tps", "output_tps", "peak_gib")


def simulate(job, *, detailed=False):
    quant, c, mode = job
    log = []
    rows = s.search(
        b200(),
        1,
        device=s.DEVICES["b200"],
        **WORKLOAD,
        **LIMITS,
        integrated=(
            dict(operators=True, buffering=dict(staged=True)) if detailed else True
        ),
        performance_model=mode,
        batches=[c],
        objective="throughput",
        certify=dict(
            plans=[{}],
            multiple=10,
            required=["operators", "staged"] if detailed else [],
            keep=1,
            log=log,
            variants={quant: dict(quant=quant)},
        ),
    )
    (r,) = log
    (x,) = r["cases"]["base"]
    assert (
        bool(rows)
        == (r["status"] == "accepted")
        == (x["ttft_ms"] <= 2000 and x["tpot_ms"] <= 30)
    )
    assert x["itl_samples"] == 10 * c * 1023
    assert isclose(x["input_tps"], x["output_tps"] * 8)
    assert not rows or len(rows[0].requests) == 10 * c
    assert x["workload"]["same_volume"]
    out = dict(
        quant=quant,
        concurrency=c,
        requests=10 * c,
        performance_model=mode,
        **{k: round(x[k], 8) for k in COLUMNS[:-1]},
        peak_gib=round(x["peak_bytes"] / 2**30, 8),
        status=r["status"],
        reasons="|".join(r["reasons"]),
        max_itl_ms=round(x["itl_ms"], 8),
        intervals=x["itl_samples"],
    )
    if detailed:
        used = r["pricing"]["base"]["applied"]
        assert {"operators", "staged"} <= set(used)
        out["applied"] = "|".join(used)
    del rows, log
    gc.collect()
    return out


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {
        (r["quant"], int(r["concurrency"]), r["performance_model"]): r for r in rows
    }
    assert len(rows) == len(table) == len(AXES) and set(table) == set(AXES)
    return table


def compare(old, new):
    result = {}
    for q, model in product(QUANT, MODES):
        keys = [k for k in AXES if k[0] == q and k[2] == model]

        def stats(table):
            good = [table[k] for k in keys if table[k]["status"] == "accepted"]
            best = max(good, key=lambda x: float(x["output_tps"]))
            return dict(
                max_c=max(int(x["concurrency"]) for x in good),
                best_c=int(best["concurrency"]),
                output_tps=float(best["output_tps"]),
            )

        result[q + "/" + model] = dict(
            previous=stats(old),
            current=stats(new),
            changes=sum(new[k]["status"] != old[k]["status"] for k in keys),
            max_delta={
                field: max(
                    abs(float(new[k][field]) - float(old[k][field])) for k in keys
                )
                for field in COLUMNS
            },
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--refined",
        action="store_true",
        help="Require operator substeps and staged Tile prices",
    )
    p.add_argument("--baseline", type=Path, default=Path("docs/data/b200-v2828.csv"))
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse partial rows only for the same source revision",
    )
    args = p.parse_args()
    if args.output is None:
        args.output = Path(
            "build/b200-refined-v215.csv" if args.refined else "build/b200-v215.csv"
        )
    cache = args.output.with_suffix(".partial")
    cache.mkdir(parents=True, exist_ok=True)
    rows = {}

    def path(job):
        return cache / ("%s-%02d-%s.json" % job)

    if args.resume:
        for job in AXES:
            if path(job).is_file():
                item = json.loads(path(job).read_text("utf8"))
                if (
                    item["quant"],
                    item["concurrency"],
                    item["performance_model"],
                ) != job or (("applied" in item) != args.refined):
                    raise ValueError("incompatible partial row: " + str(path(job)))
                rows[job] = item
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {
            pool.submit(simulate, job, detailed=args.refined): job
            for job in AXES
            if job not in rows
        }
        for f in as_completed(tasks):
            k = tasks[f]
            rows[k] = f.result()
            temp = path(k).with_suffix(".tmp")
            temp.write_text(json.dumps(rows[k], allow_nan=False), encoding="utf8")
            temp.replace(path(k))
            print(len(rows), *k, rows[k]["status"], flush=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        table = csv.DictWriter(out, fieldnames=list(rows[AXES[0]]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows[k] for k in AXES)
    print(json.dumps(compare(read(args.baseline), read(args.output)), indent=2))


if __name__ == "__main__":
    main()
