"""Hold TP, request count, precision and scheduler constant across MLA and DSA."""
import csv
from dataclasses import replace
from pathlib import Path

from ifsim import DEVICES, Model, Plan, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    sparse = Model.from_hf(ROOT)
    dense = replace(sparse, index_heads=0, index_top=0, index_dim=0)
    for label, model, layout in (("MLA", dense, "scattered"), ("DSA", sparse, "compact"),
                                 ("DSA", sparse, "scattered")):
        for splits in (1, 4, 8, 16):
            r = predict(model, Plan(tp=8), device=DEVICES["b200"], prompt=8192, output=1024,
                        quant="fp8", kv_dtype="bf16", block=16, performance_model="hardware_aware",
                        attention_backend="split_kv", kv_splits=splits, dsa_layout=layout,
                        exact_decode=True)
            dec = r.decode_ms
            yield dict(model=label, layout=layout if model.index_top else "", splits=splits,
                       fits=r.fits, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms, output_tps=r.output_tps,
                       index_ms=sum(dec.get(name, 0) for name in
                                    ("index_query", "index_key", "index_weight", "index_score", "index_topk")),
                       core_ms=dec["mla_decode"], reduce_ms=dec.get("split_kv_reduce", 0),
                       prefill_pairs=r.prefill_work["attention_pairs"],
                       page_bytes=r.decode_work["attention_page_bytes"],
                       history_bytes=r.decode_work["history_read_bytes"],
                       workspace_bytes=r.decode_work["attention_workspace_bytes"],
                       peak_gib=r.peak.total/2**30)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-latent.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
