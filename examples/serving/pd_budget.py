"""Theoretical inventory and hourly budget sweep, no measured prices or timings."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, PDConfig, Plan, search


ROOT = Path(__file__).resolve().parent


def compare():
    model = Model.from_hf(ROOT/"qwen3.8-27b")
    config = PDConfig(**json.loads((ROOT/"pd-budget.json").read_text()))
    results = search(model, 5, pd=config, device=DEVICES["h200"], objective="goodput",
                     batches=[4], pd_prefill_plans=[Plan(), Plan(batch=2)],
                     pd_routings=["least_loaded", "earliest_finish", "round_robin"],
                     prompt=2048, output=16, prefill_chunk_size=1024,
                     max_ttft_ms=350, max_tpot_ms=30)
    for r in results:
        m = r.metrics
        yield dict(p=m["prefill_cards"], d=m["decode_cards"], p_batch=r.pd.prefill_plan.batch,
                   routing=r.pd.route_policy, cost_hour=m["hourly_cost"],
                   missed=len(r.joint_slo["missed_ids"]), max_ttft_ms=m["ttft_ms"]["max"],
                   max_gap_ms=m["max_gap_ms"]["max"], hbm_stall_ms=m["hbm_stall_ms"],
                   output_tps=r.output_tps, goodput_tps=m["goodput_tps"],
                   cost_million=m["cost_per_million_good_tokens"])


if __name__ == "__main__":
    rows = list(compare())
    with (ROOT/"pd-budget.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
