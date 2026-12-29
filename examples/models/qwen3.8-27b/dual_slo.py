"""Reproduce the B200 two-deadline comparison in docs/dual-slo.md."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, Plan, predict

root = Path(__file__).resolve().parent
model = Model.from_hf(root)
trace = json.loads((root / "deadlines.json").read_text())
opts = dict(device=DEVICES["b200"], requests=trace, prefill_chunk_size=512,
            max_num_batched_tokens=768, block=16)


def sweep():
    for first, gap in [(None, 8), (20, 8), (19.5, 8), (19, 8), (18, 8), (19.5, 7), (19.5, 6)]:
        result = predict(model, Plan(batch=3), target_ttft_ms=first, target_tpot_ms=gap, **opts)
        chunks = [x["query"] for row in result.timeline for x in row["lanes"]
                  if x["id"] == "C" and not x["decode"]]
        yield dict(target_ttft_ms=first, target_tpot_ms=gap, c_chunks="+".join(map(str, chunks)),
                   **{j["id"]+"_ttft_ms": j["ttft_ms"] for j in result.requests},
                   max_itl_ms=result.metrics["itl_ms"]["max"],
                   missed_first=result.ttft_slo["missed"] if first else None,
                   missed_gaps=result.tpot_slo["missed"],
                   joint_attainment=result.joint_slo["attainment"] if first else None,
                   output_tps=result.output_tps)


if __name__ == "__main__":
    data = list(sweep())
    with (root / "b200-dual.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
