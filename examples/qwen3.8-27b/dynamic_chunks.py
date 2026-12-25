"""Reproduce the continuous B200 deadline sweep in docs/dynamic.md."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, Plan, predict

root = Path(__file__).resolve().parent
model = Model.from_hf(root)
trace = json.loads((root / "arrivals.json").read_text())
opts = dict(device=DEVICES["b200"], requests=trace, block=16,
            prefill_chunk_size=512, max_num_batched_tokens=768)


def sweep():
    for policy, deadline in [("priority", None), ("fcfs", None),
                             *[("priority", x) for x in (6, 6.72, 7, 8, 10, 13)]]:
        r = predict(model, Plan(batch=2), scheduling_policy=policy,
                    target_tpot_ms=deadline, **opts)
        ttft = {j["id"]: j["ttft_ms"] for j in r.requests}
        chunks = [x["query"] for row in r.timeline for x in row["lanes"] if x["id"] == "D" and not x["decode"]]
        yield dict(policy=policy, target_ms=deadline, rounds=len(r.timeline),
                   d_chunks="+".join(map(str, chunks)), c_ttft_ms=ttft["C"], d_ttft_ms=ttft["D"],
                   mean_tpot_ms=r.tpot_ms, max_itl_ms=r.metrics["itl_ms"]["max"],
                   missed=r.tpot_slo["missed"] if r.tpot_slo else None,
                   output_tps=r.output_tps)


if __name__ == "__main__":
    data = list(sweep())
    with (root / "b200-dynamic.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
