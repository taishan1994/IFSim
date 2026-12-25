"""Four B200s. Compare synchronous and asynchronous migrations over two fabrics."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, Plan, ServingConfig, Topology, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    model = Model.from_hf(ROOT)
    requests = json.loads((ROOT/"concurrent-arrivals.json").read_text(encoding="utf-8"))
    for fabric, topology in (("local", None), ("remote", Topology(2, 100, 50))):
        for limit in (1, 2):
            for overlap, mode in ((0, "none"), (1, "none"), (1, "hbm"), (1, "full")):
                cfg = ServingConfig("fixed", 16, dp_migration="balance", copy_overlap=overlap,
                                    max_inflight=limit, contention=mode)
                result = predict(model, Plan(dp=2, tp=2, batch=4), device=DEVICES["b200"],
                                 block=16, serving=cfg, topology=topology, requests=requests)
                dp = result.metrics["dp"]
                yield dict(fabric=fabric, limit=limit, overlap=overlap, contention=mode,
                           **{k: dp[k] for k in ("count", "peak_inflight", "bytes", "copy_ms",
                              "copy_wall_ms", "link_wait_ms", "hbm_wait_ms", "compute_stall_ms")},
                           ttft_ms=result.ttft_ms, tpot_ms=result.tpot_ms,
                           elapsed_ms=result.elapsed_ms, output_tps=result.output_tps)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-concurrent-migration.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
