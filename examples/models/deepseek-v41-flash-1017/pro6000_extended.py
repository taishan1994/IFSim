"""Page-cap sensitivity. The baseline 10,000 pages only admit 17 full reservations."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pro6000_replay import sample, summarize, ROOT, BASE, SEEDS


def extended_sample(args):
    BASE["max_cache_pages"] = 65536
    return sample(args)


if __name__ == "__main__":
    results = {}
    tail = "--tail" in sys.argv
    grid = range(24,28) if tail else range(18,24)
    out = ROOT/("pro6000-p0-tail.json" if tail else "pro6000-p0-expanded.json")
    with ProcessPoolExecutor(max_workers=4 if tail else 6) as pool:
        tasks = [pool.submit(extended_sample,(c,1024,s)) for s in SEEDS for c in grid]
        for task in as_completed(tasks):
            r = task.result()
            results[r["concurrency"],r["seed"]] = r
            print(r["seed"],r["concurrency"],r["tpot_ms"],flush=True)
            rows = [summarize([results[c,s] for s in SEEDS]) for c in grid
                    if all((c,s) in results for s in SEEDS)]
            out.write_text(json.dumps(dict(max_cache_pages=65536,rows=rows),indent=2),encoding="utf8")
