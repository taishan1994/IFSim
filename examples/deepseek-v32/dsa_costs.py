"""One-variable comparisons, illustrative transaction and latency assumptions."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, Plan, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    m = Model.from_hf(ROOT)
    radix = dict(dsa_sort="radix")
    aligned = dict(radix, dsa_transaction_bytes=256)
    gather = dict(aligned, dsa_gather_latency_ns=200, dsa_gather_parallelism=256)
    for label, options in [
        ("baseline", {}),
        ("bitonic", dict(dsa_sort="bitonic")),
        ("radix", radix),
        ("aligned", aligned),
        ("gather", gather),
        ("streaming", dict(gather, dsa_fusion_mode="streaming")),
        ("streaming_sync", dict(gather, dsa_fusion_mode="streaming", dsa_barrier_ns=10)),
        ("materialized", dict(gather, dsa_fusion_mode="materialized", dsa_barrier_ns=10)),
        ("striped", dict(gather, dsa_fusion_mode="streaming", dsa_barrier_ns=10,
                         dsa_layout="striped")),
        ("low_parallelism", dict(gather, dsa_fusion_mode="streaming", dsa_barrier_ns=10,
                                 dsa_gather_parallelism=16)),
    ]:
        opts = dict(device=DEVICES["b200"], quant="fp8", prompt=8192, output=1024,
                    kv_dtype="bf16", block=16, performance_model="hardware_aware",
                    attention_backend="split_kv", kv_splits=16, sliding_window=4096,
                    dsa_layout="recent", dsa_fusion=16, exact_decode=True)
        opts.update(options)
        r = predict(m, Plan(tp=8), **opts)
        pre, dec, work = r.prefill_ms, r.decode_ms, r.prefill_work
        yield dict(case=label, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms, output_tps=r.output_tps,
                   prefill_sort_ms=pre.get("index_sort", 0), decode_sort_ms=dec.get("index_sort", 0),
                   union_ms=pre.get("dsa_union", 0), prefill_core_ms=pre["mla_prefill"],
                   decode_core_ms=dec["mla_decode"], extra_l2_bytes=work["attention_gather_l2_extra"],
                   extra_hbm_bytes=work["attention_gather_hbm_extra"],
                   gather_bound_us=work.get("attention_gather_latency_us", 0),
                   barrier_us=work.get("attention_fusion_stall_us", 0),
                   workspace_bytes=work["attention_workspace_bytes"], peak_gib=r.peak.total/2**30,
                   fits=r.fits)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-dsa-costs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
