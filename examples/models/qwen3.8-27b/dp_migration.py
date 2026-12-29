"""Two B200 replicas with fixed output priors and a controlled DP imbalance."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, Model, Plan, ServingConfig, Topology, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    model = Model.from_hf(ROOT)
    trace = json.loads((ROOT/"dp-arrivals.json").read_text(encoding="utf-8"))
    for fabric, topology in (("local", None), ("remote", Topology(1, 50, 50))):
        for policy in ("off", "balance", "cost_aware"):
            for overlap in ([0] if policy == "off" else [0, .5, 1]):
                config = ServingConfig("fixed", 16, dp_migration=policy, copy_overlap=overlap)
                result = predict(model, Plan(dp=2, batch=2), device=DEVICES["b200"], block=16,
                                 requests=trace, topology=topology, serving=config)
                dp = result.metrics["dp"]
                yield dict(fabric=fabric, policy=policy, overlap=overlap,
                           **{k: dp[k] for k in ("count", "bytes", "copy_ms", "hidden_ms", "exposed_ms")},
                           ttft_ms=result.ttft_ms, tpot_ms=result.tpot_ms, elapsed_ms=result.elapsed_ms,
                           output_tps=result.output_tps)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-dp-migration.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
