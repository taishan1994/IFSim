"""Full continuous replay sweep. Run from this directory with IFSim installed."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pro6000_search import ROOT, SEEDS, BASE, run_one


def sample(args):
    c, output, seed = args
    row = run_one(c, output, seeds=[seed])
    run = row["metrics"]["runs"][0]
    return dict(seed=seed, concurrency=c, output=output, fits=row["fits"],
                elapsed_ms=row["elapsed_ms"], ttft_ms=row["ttft_ms"], tpot_ms=row["tpot_ms"],
                peak_bytes=row["peak_bytes"], p99_itl_ms=run["tokens"]["p99_itl_ms"],
                max_itl_ms=row["max_itl_ms"], discarded=row["discarded"],
                draft_ms=row["draft_ms"], requests=10*c)


def summarize(rows):
    c, output = rows[0]["concurrency"], rows[0]["output"]
    mean = lambda field: sum(r[field] for r in rows)/len(rows)
    rate = 1000*10*c/mean("elapsed_ms")
    fits = all(r["fits"] for r in rows)
    return dict(concurrency=c, requests=10*c, fits=fits,
                meets_slo=fits and (mean("ttft_ms") <= 2000 if output==1 else mean("tpot_ms") <= 30),
                ttft_ms=mean("ttft_ms"), tpot_ms=mean("tpot_ms") if output>1 else None,
                input_tps=rate*8192, output_tps=rate*output,
                peak_bytes=max(r["peak_bytes"] for r in rows),
                max_itl_ms=max(r["max_itl_ms"] or 0 for r in rows), runs=rows)


def main():
    # Enforce the logical page reservation cap, including full compressed history.
    limits = {o: BASE["max_cache_pages"]//((8192+o-2)//BASE["block"]+1) for o in (1,1024)}
    tasks = [(c,o,s) for s in SEEDS for o,n in limits.items() for c in range(n,0,-1)]
    results = {}
    with ProcessPoolExecutor(max_workers=9) as pool:
        futures = [pool.submit(sample,t) for t in tasks]
        for f in as_completed(futures):
            r = f.result()
            results[r["concurrency"],r["output"],r["seed"]] = r
            print(r["seed"], r["output"], r["concurrency"], r["ttft_ms"], r["tpot_ms"], flush=True)
    payload = dict(method="continuous_batch_replay", seeds=SEEDS, scenarios={})
    for o,n in limits.items():
        rows = [summarize([results[c,o,s] for s in SEEDS]) for c in range(1,n+1)]
        key = "input_tps" if o==1 else "output_tps"
        valid = [r for r in rows if r["meets_slo"]]
        best = max(valid,key=lambda r:(round(r[key],7),r["concurrency"]))
        payload["scenarios"]["ttft_input" if o==1 else "tpot_output"] = dict(
            rows=rows, winner=best, max_feasible=max(r["concurrency"] for r in valid))
    (ROOT/"pro6000-p0-replay.json").write_text(json.dumps(payload,indent=2),encoding="utf8")
    with (ROOT/"pro6000-p0-replay.csv").open("w",newline="",encoding="utf8") as file:
        writer = csv.DictWriter(file,["scenario"]+[k for k in rows[0] if k!="runs"],extrasaction="ignore")
        writer.writeheader()
        for name,scenario in payload["scenarios"].items():
            for row in scenario["rows"]:
                writer.writerow(dict(row,scenario=name))


if __name__ == "__main__":
    main()
