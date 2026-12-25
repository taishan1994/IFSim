"""Reproducible CUDA scenarios. All host timings are hypothetical inputs."""
import csv
import json
from pathlib import Path

from ifsim import CudaConfig, DEVICES, Model, Plan, ServingConfig, predict

ROOT = Path(__file__).resolve().parent


def graphs(model):
    for mode in ("off", "decode", "all"):
        cfg = CudaConfig(cuda_graph=mode != "off", graph_scope="decode" if mode == "decode" else "all",
                         launch_us=.5, replay_us=5, capture_us=1000)
        r = predict(model, Plan(), prompt=8192, output=1024, device=DEVICES["b200"],
                    exact_decode=True, cuda=cfg)
        yield dict(mode=mode, launch_us=cfg.launch_us, replay_us=cfg.replay_us, capture_us=cfg.capture_us,
                   **r.execution["cuda_totals"], ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms,
                   elapsed_ms=r.ttft_ms+1023*r.tpot_ms, output_tps=r.output_tps)


def streams(model):
    trace = json.loads((ROOT/"concurrent-arrivals.json").read_text(encoding="utf-8"))
    serving = ServingConfig("fixed", 16, dp_migration="balance", copy_overlap=1,
                            max_inflight=2, contention="full")
    for mode, priority in (("round", "fair"), ("kernel", "fair"),
                           ("kernel", "compute_first"), ("kernel", "copy_first")):
        for streams, engines in ((1, 2), (2, 1), (2, 2)):
            cfg = CudaConfig(arbitration=mode, priority=priority, copy_streams=streams, dma_engines=engines)
            r = predict(model, Plan(tp=2, dp=2, batch=4), device=DEVICES["b200"], block=16,
                        requests=trace, serving=serving, cuda=cfg)
            d = r.metrics["dp"]
            yield dict(arbitration=mode, priority=priority, streams=streams, engines=engines,
                       **{k: d[k] for k in ("count", "peak_dma", "stream_wait_ms", "engine_wait_ms",
                          "dma_wall_ms", "compute_stall_ms")}, tpot_ms=r.tpot_ms, elapsed_ms=r.elapsed_ms,
                       output_tps=r.output_tps)


if __name__ == "__main__":
    m = Model.from_hf(ROOT)
    for name, sweep in (("graph", graphs), ("streams", streams)):
        rows = list(sweep(m))
        with (ROOT/f"b200-cuda-{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
