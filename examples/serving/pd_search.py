"""Compare all 24 four-card candidates, including deadline misses."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, PDConfig, Plan, predict

ROOT = Path(__file__).resolve().parent


def compare():
    model = Model.from_hf(ROOT/"qwen3.8-27b")
    base = json.loads((ROOT/"pd-b200-h200.json").read_text(encoding="utf-8"))
    for pipeline in (False, True):
        for p in (1, 2, 3):
            for slots in (2, 4):
                for clients in (4, 8):
                    cfg = PDConfig(**dict(base, pipeline=pipeline, prefill_instances=p,
                                          decode_instances=4-p, concurrency=clients))
                    r = predict(model, Plan(batch=slots), pd=cfg, device=DEVICES["h200"],
                                prompt=8192, output=128, prefill_chunk_size=2048,
                                target_ttft_ms=2000, target_tpot_ms=30)
                    m = r.metrics
                    yield dict(pipeline=pipeline, p=p, d=4-p, slots=slots, clients=clients,
                               met=r.joint_slo["met"], ttft_max_ms=m["ttft_ms"]["max"],
                               mean_tpot_ms=r.tpot_ms, gap_max_ms=m["max_gap_ms"]["max"],
                               overlap_request_ms=m["overlap_request_ms"],
                               concurrent_ms=m["concurrent_ms"], elapsed_ms=r.elapsed_ms,
                               input_tps=r.input_tps, output_tps=r.output_tps)


if __name__ == "__main__":
    rows = list(compare())
    rows.sort(key=lambda r: (not r["met"], -r["output_tps"]))
    with (ROOT/"pd-b200-h200.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
