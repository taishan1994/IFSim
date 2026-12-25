"""Window and position sensitivity, fixed projection precision and TP."""
import csv
from dataclasses import replace
from pathlib import Path

from ifsim import DEVICES, Model, Plan, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    sparse = Model.from_hf(ROOT)
    dense = replace(sparse, index_heads=0, index_top=0, index_dim=0)
    for model, layout, window, fusion in [
        (dense, "scattered", 0, 1), (dense, "scattered", 4096, 1),
        (sparse, "compact", 0, 1), (sparse, "scattered", 4096, 1),
        *((sparse, layout, 4096, f)
          for layout in ("compact", "recent", "sink_recent", "striped") for f in (1, 16)),
        *((sparse, "recent", 4096, f) for f in (4, 8, 32, 64)),
    ]:
        r = predict(model, Plan(tp=8), device=DEVICES["b200"], prompt=8192, output=1024,
                    quant="fp8", kv_dtype="bf16", block=16, performance_model="hardware_aware",
                    attention_backend="split_kv", kv_splits=16, exact_decode=True,
                    sliding_window=window, dsa_layout=layout, dsa_fusion=fusion)
        pre = r.prefill_work
        yield dict(model="DSA" if model.index_top else "MLA", layout=layout if model.index_top else "",
                   window=window, fusion=fusion, fits=r.fits, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms,
                   output_tps=r.output_tps, core_ms=r.prefill_ms["mla_prefill"],
                   pairs=pre["attention_pairs"], padded=pre["attention_padded_pairs"],
                   loaded=pre["attention_kv_loaded_rows"], saved=pre["attention_fusion_saved_rows"],
                   merge_ops=pre["attention_fusion_ops"], decode_page_bytes=r.decode_work["attention_page_bytes"],
                   cache_mib=r.peak.cache/2**20)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-window-fusion.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
