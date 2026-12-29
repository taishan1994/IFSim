"""Cold-to-warm Qwen3.8-27B prefix reuse with a fixed request stream."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, search

ROOT = Path(__file__).resolve().parent


def compare():
    pools = json.loads((ROOT/"prefix-pools.json").read_text(encoding="utf8"))
    pd = json.loads((ROOT/"prefix-pd.json").read_text(encoding="utf8"))
    rows = search(Model.from_hf(ROOT/"qwen3.8-27b"), 2, device=DEVICES["h200"],
                  pd=pd, cache_configs=pools, batches=[4], objective="goodput",
                  prompt=8192, output=32, prefill_chunk_size=1024,
                  max_ttft_ms=600, max_tpot_ms=30)
    for r in rows:
        m = r.metrics
        c = m["prefix_cache"]
        yield dict(**{tier+"_gib": c["config"][tier+"_bytes"]/2**30
                      for tier in ("hbm", "dram", "nvme")},
                   hit_rate=c["hit_rate"], computed_tokens=c["computed_tokens"],
                   reload_bytes=c["reload_bytes"], ttft_max_ms=m["ttft_ms"]["max"],
                   gap_max_ms=m["max_gap_ms"]["max"], output_tps=r.output_tps,
                   goodput_tps=m["goodput_tps"], missed=len(r.joint_slo["missed_ids"]))


if __name__ == "__main__":
    results = list(compare())
    with (ROOT/"prefix-search.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
