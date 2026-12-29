"""Compare IFSim attention backends, with and without a Decode saturation limit."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, PROFILES, AttentionConfig, attention_cost, predict

root = Path(__file__).resolve().parent
gpu = DEVICES["b200"]
model = Model.from_hf(root)


def sweep():
    for backend, splits in [("ideal", None), ("flash", None), ("paged", None),
                            *[("split_kv", n) for n in (1, 2, 4, 8, 16)]]:
        r = predict(model, device=gpu, prompt=8192, output=1024, block=16,
                    exact_decode=True, performance_model="hardware_aware",
                    attention_backend=backend, kv_splits=splits)
        yield dict(backend=backend, splits=splits, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms,
                   output_tps=r.output_tps, prefill_attention_ms=r.prefill_ms["attention"],
                   decode_core_ms=r.decode_ms["attention"],
                   decode_reduce_ms=r.decode_ms.get("split_kv_reduce", 0),
                   workspace_bytes=r.decode_work.get("attention_workspace_bytes", 0),
                   cache_bytes=r.peak.cache)


def partitions():
    for saturation in (1, 148):
        for splits in (1, 2, 4, 8, 16):
            cfg = AttentionConfig("split_kv", splits=splits, saturation_ctas=saturation)
            cost = attention_cost(1, 1, 8192, model.heads, model.kv_heads, model.dim,
                                  gpu.hardware(), config=cfg, profile=PROFILES["b200_sxm"],
                                  block=16, decode=True)
            yield dict(saturation=saturation, **cost.stats, dominant=cost.estimate["dominant"],
                       hbm_bytes=cost.core.hbm_bytes, l2_bytes=cost.estimate["l2_bytes"],
                       smem_bytes=cost.estimate["smem_bytes"], us=cost.us)


if __name__ == "__main__":
    for name, rows in (("b200-attention.csv", list(sweep())),
                       ("b200-split-kv.csv", list(partitions()))):
        with (root/name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
