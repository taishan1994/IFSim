"""Aggregate local replay traces into wall-time and request-time ledgers."""
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
import math
from statistics import mean

from pro6000_bottleneck import CACHE, MODES, search

ROOT = search.ROOT
SEEDS = search.SEEDS
DATA = ROOT / "pro6000-bottleneck.json"


def quantiles(values):
    v = sorted(values)
    return [v[math.ceil(len(v)*p)-1] for p in (.5, .95, .99, 1)] if v else []


def read(c, mode, seed):
    return json.loads((CACHE / f"{c}-{mode}-{seed}.json").read_text())


def attribute(c, seed):
    with gzip.open(CACHE / f"{c}-base-{seed}.trace.json.gz") as file:
        jobs, rounds = json.load(file)
    stats = read(c, "base", seed)
    clocks = [sorted(j[k] for j in jobs) for k in ("arrival_ms", "start_ms")]
    clocks += [sorted(j["token_ms"][i] for j in jobs) for i in (0,-1)]
    ops = defaultdict(Counter)
    phases = defaultdict(Counter)
    last = 0.
    work = Counter()
    for r in rounds:
        a, b = r["start_ms"], r["end_ms"]
        assert a >= last and abs(sum(r["ops_ms"].values())-(b-a)) < 1e-6
        # Multi-token verification uses prefill kernels but serves post-first-token requests.
        prompt = [l["history"] < 8192 for l in r["lanes"]]
        phase = "input" if all(prompt) else "mixed" if any(prompt) else "generation"
        phases[phase]["rounds"] += 1
        work.update(r["work"])
        for left, right, bill, kind in [(last,a,{"draft":a-last},"draft"),(a,b,r["ops_ms"],phase)]:
            if left == right:
                continue
            arrived, started, first, done = [bisect_right(v,left) for v in clocks]
            # All request transitions occur on round boundaries for this closed loop.
            assert all(bisect_right(v,left)==bisect_right(v,math.nextafter(right,left)) for v in clocks)
            weights = dict(wall=1, queue=(arrived-started)/len(jobs),
                           first=(started-first)/len(jobs), tpot=(first-done)/len(jobs)/1023)
            for key, weight in weights.items():
                phases[kind][key] += (right-left)*weight
                for name,ms in bill.items():
                    if ms:
                        ops[name][key] += ms*weight
        last = b
    assert abs(last-stats["elapsed_ms"])<1e-5
    assert abs(phases["draft"]["wall"]-stats["draft_ms"])<1e-5
    for key, target in [("wall",last), ("tpot",stats["tpot_ms"]), ("queue",mean(j["queue_ms"] for j in jobs))]:
        assert abs(sum(x[key] for x in ops.values())-target)<1e-5
    assert abs(sum(x["first"]+x["queue"] for x in ops.values())-stats["ttft_ms"])<1e-5
    assert abs(sum(v for k,v in work.items() if k.endswith(".traffic_bytes"))-work["modeled_hbm_bytes"])<1
    itl = [b-a for j in jobs for a,b in zip(j["token_ms"],j["token_ms"][1:])]
    tails = {k:[j[k] for j in jobs] for k in ("queue_ms","ttft_ms")}
    tails.update(itl=itl)
    end = {r["end_ms"]:any(l["history"]<8192 for l in r["lanes"]) for r in rounds}
    long = [end[b] for j in jobs for a,b in zip(j["token_ms"],j["token_ms"][1:]) if b-a>400]
    return ops, phases, work, tails, (len(long),sum(long))


def aggregate(c):
    runs = [attribute(c,s) for s in SEEDS]
    def average(items):
        total = Counter()
        for row in items:
            total.update(row)
        return {k:v/len(items) for k,v in total.items() if v}
    tables = {}
    for i,name in enumerate(("ops","phases")):
        keys = sorted(set().union(*(r[i] for r in runs)))
        tables[name] = {k:average([r[i][k] for r in runs]) for k in keys}
    tables["work"] = average([r[2] for r in runs])
    for k in runs[0][3]:
        values = [x for r in runs for x in r[3][k]]
        tables[k] = quantiles(values)
        if k=="itl" and values:
            tables["over_30"] = mean(x>30 for x in values)
            tables["zero"] = mean(x==0 for x in values)
    tables["long_itl_total"], tables["long_itl_ending_with_prompt"] = map(sum,zip(*(r[4] for r in runs)))
    tables["ttft_over_2s"] = sum(t>2000 for r in runs for t in r[3]["ttft_ms"])
    tables["sensitivity"] = {}
    for mode in MODES:
        rows = [read(c,mode,s) for s in SEEDS]
        avg = {k:mean(r[k] or 0 for r in rows) for k in rows[0]}
        avg["by_seed"] = dict(zip(SEEDS,rows))
        avg["tps"] = 1000*10*c*(8192 if c==5 else 1024)/avg["elapsed_ms"]
        tables["sensitivity"][mode] = avg
    return tables


def grid():
    def load(name):
        return json.loads((ROOT/f"pro6000-p0-{name}.json").read_text())
    base = load("replay")["scenarios"]
    rows = base["tpot_output"]["rows"]+load("expanded")["rows"]+load("tail")["rows"]
    assert [r["concurrency"] for r in rows]==list(range(1,28))
    return base["ttft_input"]["rows"], rows


if __name__=="__main__":
    data = {}
    for c,rows in zip((5,25),grid()):
        d = data[c] = aggregate(c)
        for r in rows[c-1]["runs"]:
            for k in ("elapsed_ms","ttft_ms","tpot_ms"):
                assert abs(read(c,"base",r["seed"])[k]-(r[k] or 0))<1e-6
    DATA.write_text(json.dumps(data,indent=2,sort_keys=True))
