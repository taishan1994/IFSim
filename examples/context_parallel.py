"""Rebuild the context-parallel examples with one request and no measured data."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, Plan, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    for name, plans in (
        ("qwen3-8b", [Plan(), Plan(cp=2), Plan(pcp=2), Plan(cp=4), Plan(cp=2, pcp=2)]),
        ("qwen3.8-27b", [Plan(), Plan(cp=2), Plan(tp=8), Plan(tp=8, dcp=2)]),
    ):
        model = Model.from_hf(ROOT/name)
        for plan in plans:
            r = predict(model, plan, device=DEVICES["b200"], prompt=8192, output=1024,
                        block=16, exact_decode=True)
            yield dict(model=name, cards=plan.cards, tp=plan.tp, cp=plan.cp,
                       pcp=plan.pcp, dcp=plan.dcp, cache_mib=r.peak.cache/2**20,
                       ring_mib=r.prefill_work.get("cp_ring_kv_bytes", 0)/2**20,
                       history_mib=r.decode_work["history_read_bytes"]/2**20,
                       merge_us=r.decode_ms.get("cp_softmax_merge", 0)*1000,
                       ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms, output_tps=r.output_tps)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-context.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
