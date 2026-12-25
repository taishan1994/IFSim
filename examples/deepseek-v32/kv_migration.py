"""Controlled 8xB200 EP imbalance and a second wave of requests."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, ServingConfig, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    model = Model.from_hf(ROOT)
    trace = [Request(str(i), 128, n) for i, n in enumerate([12, 1, 1, 1, 10, 1, 1, 1])]
    trace.extend(Request("late"+str(i), 64, n, 500) for i, n in enumerate([3, 4, 2, 3]))
    for estimator in ("oracle", "fixed", "online"):
        for migration in ("off", "balance", "cost_aware"):
            result = predict(model, Plan(tp=2, ep=4, batch=2), device=DEVICES["b200"],
                             quant="fp8", requests=trace, ep_policy="round_robin", block=16,
                             serving=ServingConfig(estimator, 8, migration=migration, startup_us=5))
            yield dict(estimator=estimator, migration=migration,
                       mae=result.metrics["forecast"]["mae"], **result.metrics["migration"],
                       ttft_ms=result.ttft_ms, tpot_ms=result.tpot_ms,
                       first_wave_ms=max(r["completion_ms"] for r in result.requests[:8]),
                       elapsed_ms=result.elapsed_ms, tps=result.output_tps)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"kv-migration.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
