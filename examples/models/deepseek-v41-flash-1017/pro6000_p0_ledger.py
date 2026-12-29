"""Static attribution only. The SLO search is performed by pro6000_replay."""
import json
from collections import defaultdict
from pro6000_search import ROOT, MODEL, BASE, predict, Plan


def ledger(c, output):
    opts = dict(BASE, prompt=8192, output=output, decode_batch=0, prefill_chunk_size=None,
                max_num_batched_tokens=None, max_cache_pages=None,
                cuda=dict(BASE["cuda"],kernel_trace=True))
    r = predict(MODEL, Plan(tp=4,batch=c), **opts)
    phases = {}
    for sub in r.execution["submissions"]:
        layers = defaultdict(dict)
        for item in sub["program"]:
            ops = layers[item["layer"]]
            name = item["op"]
            ops[name] = ops.get(name,0.0) + item["isolated_ms"]
        phases[str(sub["batch"])] = dict(layers)
    return dict(prefill_ms=r.prefill_ms,decode_ms=r.decode_ms,
                prefill_work=r.prefill_work,decode_work=r.decode_work,
                layers=phases, stages=[vars(stage) for stage in r.stages])


if __name__ == "__main__":
    result = {"ttft_input_c1":ledger(1,1),"tpot_output_c10":ledger(10,1024)}
    (ROOT/"pro6000-p0-operators.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    for key, record in result.items():
        print(key,sum(record["prefill_ms"].values()),sum(record["decode_ms"].values()))
        for label, layers in record["layers"].items():
            print(label,len(layers),sum(sum(ops.values()) for ops in layers.values()))
