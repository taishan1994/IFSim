"""Inspect policy changes at B200 admission boundaries and the worst interval.

Run after acceptance_grid.py. Both estimates use the public IFSim API.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from math import isclose
from pathlib import Path
import argparse
import csv
import json
import ifsim as s

if __package__:
    from .acceptance_grid import WORKLOAD, b200, simulate, read
else:
    from acceptance_grid import WORKLOAD, b200, simulate, read


BOUNDARIES = [
    (q, n, "hardware_aware")
    for q, low in (("bf16", 5), ("nvfp4", 13))
    for n in range(low, low + 3)
]


def boundary(job):
    return simulate(job, detailed=True)


def witness():
    c = 7
    result = s.predict(
        b200(),
        s.Plan(batch=c),
        device=s.DEVICES["b200"],
        **WORKLOAD,
        requests=[
            s.Request(str(i), WORKLOAD["prompt"], WORKLOAD["output"])
            for i in range(10 * c)
        ],
        quant="bf16",
        closed_loop=True,
        integrated=True,
        performance_model="hardware_aware",
    )
    span, key, index, start, end = max(
        (b - a, r["id"], i, a, b)
        for r in result.requests
        for i, (a, b) in enumerate(pairwise(r["token_ms"]), 1)
    )
    slices = []
    for i, row in enumerate(result.timeline, 1):
        if row["start_ms"] >= end - 1e-9 or row["end_ms"] <= start + 1e-9:
            continue
        item = {
            k: row[k]
            for k in (
                "start_ms",
                "end_ms",
                "ms",
                "tokens",
                "logits_rows",
                "lanes",
                "ops_ms",
                "peak_bytes",
            )
        }
        count = sum(x["query"] for x in item["lanes"] if x["decode"])
        item.update(round=i, decode_rows=count, prefill_rows=item["tokens"] - count)
        assert sum(x["query"] for x in item["lanes"]) == item["tokens"]
        assert isclose(sum(item["ops_ms"].values()), item["ms"])
        slices.append(item)
    assert isclose(sum(t["ms"] for t in slices), span)
    return dict(
        concurrency=c,
        request=key,
        from_token=index,
        to_token=index + 1,
        from_ms=start,
        to_ms=end,
        duration_ms=span,
        tpot_ms=next(x["tpot_ms"] for x in result.requests if x["id"] == key),
        events=slices,
    )


def single():
    for q in ("bf16", "nvfp4"):
        for name, override in (
            ("auto", {}),
            ("operators", dict(operators=True)),
            ("staged", dict(operators=True, buffering=dict(staged=True))),
            (
                "joint",
                dict(
                    operators=True,
                    buffering=dict(staged=True),
                    access=True,
                    tensors=True,
                    fusion=dict(joint=True),
                ),
            ),
        ):
            x = s.predict(
                b200(),
                device=s.DEVICES["b200"],
                **WORKLOAD,
                quant=q,
                integrated=dict(override, contract=True),
                performance_model="hardware_aware",
            )
            assert x.extensions["contract"]["status"] == "checked"
            assert x.extensions["event_ledger"]["clock_mode"] == "mean"
            yield dict(
                quant=q,
                policy=name,
                ttft_ms=x.ttft_ms,
                tpot_ms=x.tpot_ms,
                output_tps=x.output_tps,
                peak_bytes=x.peak.total,
                applied="|".join(x.pricing["applied"]),
            )


def save(file, items):
    with file.open("w", encoding="utf-8", newline="") as out:
        table = csv.DictWriter(out, fieldnames=list(items[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path, default=Path("build"))
    p.add_argument("--grid", type=Path, default=Path("docs/data/b200-v215.csv"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = {job: pool.submit(boundary, job) for job in BOUNDARIES}
        sample = pool.submit(witness)
        out = []
        for key, f in jobs.items():
            v = f.result()
            print(*key, v["status"], v["ttft_ms"], v["tpot_ms"], flush=True)
            out.append(v)
        save(a.output / "boundary-v215.csv", out)
        example = sample.result()
        (a.output / "gap-v215.json").write_text(
            json.dumps(example, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    save(a.output / "single-v215.csv", list(single()))
    if not a.grid.exists():
        print("Snapshots saved. Grid comparison requires", a.grid)
        return
    grid = read(a.grid)
    assert isclose(
        example["duration_ms"], float(grid["bf16", 7, "hardware_aware"]["max_itl_ms"])
    )
    for key, x in zip(BOUNDARIES, out, strict=True):
        y = grid[key]
        print(
            key,
            y["status"],
            "->",
            x["status"],
            "TTFT delta (ms)",
            round(x["ttft_ms"] - float(y["ttft_ms"]), 5),
        )


if __name__ == "__main__":
    main()
