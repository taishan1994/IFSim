"""Reproduce the 8192 -> 1024 chunk sweep with and without ongoing decode."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    model = Model.from_hf(ROOT)
    for size in (8192, 4096, 2048, 1024, 512, 256, 128):
        for bg in (0, 8):
            r = predict(model, device=DEVICES["b200"], prompt=8192, output=1024,
                        prefill_chunk_size=size, gdn_chunk_size=64,
                        decode_batch=bg, decode_history=8192 if bg else 0)
            yield size, bg, r


if __name__ == "__main__":
    fields = ["index", "history", "query", "decode_history", "tokens", "logits_rows",
              "linear_ms", "attention_ms", "delta_ms", "ms", "matrix_bytes",
              "history_read_bytes", "state_read_bytes", "hbm_bytes"]
    with (ROOT / "b200-chunks.csv").open("w", encoding="utf-8-sig", newline="") as a, \
            (ROOT / "b200-rounds.csv").open("w", encoding="utf-8-sig", newline="") as b:
        summary = csv.writer(a, lineterminator="\n")
        detail = csv.writer(b, lineterminator="\n")
        summary.writerow(["chunk", "decode_batch", "rounds", "ttft_ms", "tpot_ms",
                          "mixed_tpot_ms", "mixed_max_ms", "workspace_mib", "peak_gib"])
        detail.writerow(["chunk", "decode_batch", *fields])
        for size, bg, result in sweep():
            summary.writerow([size, bg, len(result.chunk_report), result.ttft_ms, result.tpot_ms,
                              result.mixed_tpot_ms, result.mixed_max_ms,
                              result.peak.activation/2**20, result.peak.total/2**30])
            for step in result.chunk_report:
                detail.writerow([size, bg, *(step[key] for key in fields)])
