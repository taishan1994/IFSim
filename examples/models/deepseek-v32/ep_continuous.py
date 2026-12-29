"""Uneven EP arrivals, fixed 2-way TP × 4-way EP on eight B200s."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, MoEConfig, Plan, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    model = Model.from_hf(ROOT)
    requests = json.loads((ROOT/"ep-arrivals.json").read_text(encoding="utf-8"))
    summary, rounds = [], []
    for policy in ("round_robin", "least_loaded"):
        for pattern in ("flat", "moving"):
            for placement in ("contiguous", "striped"):
                schedule = (0, 0.25, 0.75, 1, 0.5, 0.25) if pattern == "moving" else ()
                cfg = MoEConfig(placement=placement, hot_schedule=schedule,
                                hot_stride=64 if schedule else 0, chunks=2, overlap=1)
                r = predict(model, Plan(tp=2, ep=4, batch=2), device=DEVICES["b200"], quant="fp8",
                            requests=requests, ep_policy=policy, moe=cfg, block=16,
                            max_num_batched_tokens=256, prefill_chunk_size=128,
                            performance_model="hardware_aware", attention_backend="split_kv",
                            kv_splits=4, dsa_layout="recent", dsa_fusion=16)
                case = dict(policy=policy, pattern=pattern, placement=placement)
                summary.append(dict(**case, rounds=len(r.timeline), ttft_ms=r.ttft_ms,
                                    tpot_ms=r.tpot_ms, p95_itl_ms=r.metrics["itl_ms"]["p95"],
                                    elapsed_ms=r.elapsed_ms, tps=r.output_tps, peak_gib=r.peak_bytes/2**30))
                for row in r.timeline:
                    ep = row["ep"]
                    received = [sum(s["rank_rows"][i] for s in ep["stages"]) for i in range(4)]
                    rounds.append(dict(**case, step=ep["step"], start_ms=row["start_ms"], ms=row["ms"],
                                       hot_fraction=ep["hot_fraction"], hot_offset=ep["hot_offset"],
                                       source_tokens=ep["source_tokens"], received=received, pages=ep["pages"],
                                       critical_source=ep["critical_source"],
                                       expert_ranks=[s["critical_rank"] for s in ep["stages"]],
                                       exposed_ms=row["work"]["moe_exposed_ms"],
                                       hidden_ms=row["work"]["moe_hidden_ms"], finished=row["finished"]))
    return summary, rounds


if __name__ == "__main__":
    for name, rows in zip(("b200-ep-summary.csv", "b200-ep-rounds.csv"), sweep()):
        with (ROOT/name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
