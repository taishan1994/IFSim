"""One hypothetical interruption of the first Prefill FFN on a single B200."""
import csv
from pathlib import Path

from ifsim import CudaConfig, DEVICES, Model, Plan, predict

ROOT = Path(__file__).resolve().parent


def sweep():
    model = Model.from_hf(ROOT)
    for mode in ("off", "drain", "suspend"):
        for pool in ("off", "private", "shared"):
            cuda = CudaConfig(cta_schedule=True, cuda_graph=True, graph_pool=pool,
                              sm_preemption=mode, preempt_op="gate_up", preempt_layer=0,
                              preempt_phase="prefill", preempt_sms=64, preempt_at_us=.5,
                              preempt_duration_us=50, switch_us=.1)
            r = predict(model, Plan(), device=DEVICES["b200"], prompt=8192, output=1024,
                        cuda=cuda, kernel_details=True)
            op = next(x for x in r.chunk_report[0]["kernels"] if x["op"] == "gate_up")
            cta = op["cta"]
            yield dict(mode=mode, pool=pool, blocks=cta["blocks"], resident=cta["resident"],
                       waves=cta["waves"], tail=cta["tail_ctas"], wave_us=cta["wave_us"],
                       release_us=cta.get("release_us"), delay_us=cta["delay_us"],
                       checkpoint_bytes=cta["checkpoint_bytes"],
                       pool_bytes=r.execution["cuda_totals"].get("pool_bytes_by_stage", [0])[0],
                       peak_gib=r.peak.total/2**30, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms)


if __name__ == "__main__":
    rows = list(sweep())
    with (ROOT/"b200-sm-residency.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
