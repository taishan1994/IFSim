"""Keep EP and requests fixed to isolate placement, re-reads and overlap."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, MoEConfig, Plan, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    model = Model.from_hf(ROOT)
    for fraction, placement, chunks, overlap in [
        (0, "contiguous", 1, 0), (0, "striped", 1, 0),
        (.25, "contiguous", 1, 0), (.25, "striped", 1, 0),
        (.25, "contiguous", 4, 0), (.25, "contiguous", 4, 1),
        (.25, "striped", 4, 0), (.25, "striped", 4, .5), (.25, "striped", 4, 1),
        (.25, "striped", 8, 1), (1, "contiguous", 1, 0), (1, "striped", 1, 0),
    ]:
        r = predict(model, Plan(ep=8), device=DEVICES["b200"], prompt=8192, output=1024,
                    quant="fp8", kv_dtype="bf16", block=16, performance_model="hardware_aware",
                    attention_backend="split_kv", kv_splits=4, dsa_layout="recent", dsa_fusion=16,
                    moe=MoEConfig(fraction, placement, chunks, overlap), exact_decode=True)
        w = r.prefill_work
        yield dict(hot=fraction, placement=placement, chunks=chunks, overlap=overlap,
                   imbalance=w["moe_max_imbalance"], expert_ms=w["moe_expert_ms"],
                   dispatch_ms=w["moe_dispatch_ms"], combine_ms=w["moe_combine_ms"],
                   hidden_ms=w["moe_hidden_ms"], exposed_ms=w["moe_exposed_ms"],
                   weight_gib=w["moe_weight_bytes"]/2**30,
                   decode_weight_gib=r.decode_work["moe_weight_bytes"]/2**30,
                   padding=w["moe_padded_flops"]/w["moe_logical_flops"],
                   ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms, output_tps=r.output_tps,
                   peak_gib=r.peak.total/2**30, fits=r.fits)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-moe.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
