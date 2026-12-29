"""Reproduce the two winners and paired resource perturbations in isolated workers."""
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import ifsim.serving.streaming as streaming
import ifsim.execution_engine.compiler as compiler
import pro6000_search as search
from ifsim.hardware.execution import PROFILES
from ifsim.planner.evaluate import trace_operator_work

CACHE = search.ROOT.parents[2] / "build" / "v41-bottleneck"
MODES = ("base", "tensor", "memory", "pcie", "accept", "no_prefetch")


def sample(task):
    c, mode, seed = task
    out = CACHE / f"{c}-{mode}-{seed}.json"
    original = streaming.replay
    lookup = compiler.engram_cost

    def capture(*args, **kwargs):
        ret = original(*args, **kwargs)
        if mode == "base":
            with gzip.open(out.with_suffix(".trace.json.gz"), "wt", compresslevel=1) as file:
                json.dump(([j.report() for j in args[0]], [
                    {k: r[k] for k in ("start_ms", "end_ms", "ops_ms", "work", "lanes")}
                    for r in args[13]]), file)
        return ret

    def engram(*args, **kwargs):
        return lookup(*args, **kwargs, host_link_gbs=80 if mode=="pcie" else 64,
                      prefetch_overlap=0 if mode=="no_prefetch" else .8)

    dev = search.DEVICE
    if mode == "tensor":
        dev = replace(dev, **{k:getattr(dev,k)*1.25 for k in ("bf16","fp8","fp4")})
    if mode == "memory":
        dev = replace(dev, bandwidth=dev.bandwidth*1.25)
    topo = search.TOPOLOGY
    if mode == "pcie":
        dev = replace(dev, link=80.)
        topo = replace(topo, gpu_gbs=80., node_gbs=80.)
    acc = [p+.1 for p in search.ACCEPTANCE] if mode=="accept" else search.ACCEPTANCE
    with patch.dict(search.BASE, device=dev, topology=topo,
                    execution_profile=PROFILES["rtx_pro_6000_server"], max_cache_pages=10000 if c==5 else 65536), \
         patch.object(search,"ACCEPTANCE",acc), patch.object(streaming,"replay",capture), \
         patch.object(compiler,"engram_cost",engram), trace_operator_work(mode=="base"):
        r = search.run_one(c, 1 if c==5 else 1024, seeds=[seed])
    assert r["fits"]
    out.write_text(json.dumps({k:r[k] for k in ("elapsed_ms","ttft_ms","tpot_ms","draft_ms","max_itl_ms")}))
    print(task, r["elapsed_ms"], flush=True)


if __name__=="__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=7) as pool:
        list(pool.map(sample, [(c,m,s) for c in (5,25) for m in MODES for s in search.SEEDS]))
