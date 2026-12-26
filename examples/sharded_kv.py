"""Reproduce the two context composition examples without CUDA."""
import csv
from pathlib import Path

from ifsim import DEVICES, SYSTEMS, Model, Plan, Request, ServingConfig, predict, search

ROOT = Path(__file__).resolve().parent


def migration():
    model = Model(256, 2, 4, 2, 64, 512, 1024, 8192)
    requests = [Request(str(i), 5, n) for i, n in enumerate([8, 1, 16, 1])]
    result = predict(model, Plan(dp=2, cp=2, batch=2), requests=requests, block=4,
                     device=DEVICES["b200"], attention_backend="paged",
                     serving=ServingConfig("fixed", 16, dp_migration="balance", copy_overlap=1))
    e = result.metrics["dp"]["events"][0]
    return {key: e[key] for key in ("shard_rows", "bytes", "critical_bytes",
                                   "destination_pages", "destination_stage")}


def compare():
    model = Model.from_hf(ROOT/"deepseek-v32")
    results = search(model, 16, device=DEVICES["b200"], topology=SYSTEMS["b200_sxm"].topology(),
                     tp_sizes=[2], pp_sizes=[1], dp_sizes=[1], ep_sizes=[2],
                     cp_sizes=[2], pcp_sizes=[2], dcp_sizes=[2], batches=[1],
                     prompt=8192, output=16, prefill_chunk_size=4096, quant="int4",
                     attention_backend="split_kv", attention_saturation_ctas=148,
                     kv_split_sizes=[1,2,4,8])
    for r in results:
        w = r.decode_work
        yield dict(splits=r.execution["attention"]["splits"], cards=r.plan.cards,
                   requests=r.plan.requests, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms,
                   mla_us=1000*r.decode_ms["mla_decode"],
                   local_merge_us=1000*r.decode_ms.get("split_kv_reduce", 0),
                   state_exchange_bytes=w["dcp_partial_gather_bytes"]+w["cp_partial_gather_bytes"],
                   topk_exchange_bytes=w["dcp_topk_gather_bytes"]+w["cp_topk_gather_bytes"],
                   peak_gib=r.peak.total/2**30)


if __name__ == "__main__":
    print(migration())
    rows = list(compare())
    with (ROOT/"b200-sharded-kv.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
