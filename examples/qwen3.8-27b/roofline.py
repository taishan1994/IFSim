"""Generate the v1.8 pure-theory example tables. No CUDA or weights required."""
import csv
import json
from dataclasses import asdict
from pathlib import Path

from ifsim import DEVICES, PROFILES, Model, Plan, Scenario, gemm_candidates, predict

root = Path(__file__).resolve().parent
model = Model.from_hf(root)
gpu = DEVICES["b200"]
profile = PROFILES["b200_sxm"]
trace = json.loads((root/"deadlines.json").read_text())


def sweep():
    for mode in ("ideal", "hardware_aware", "scenario"):
        opts = dict(device=gpu, performance_model=mode)
        if mode == "scenario":
            opts["scenario"] = Scenario(tensor_efficiency=.9, hbm_efficiency=.9,
                                        scalar_efficiency=.9, l2_reuse=.95)
        r = predict(model, prompt=8192, output=1024, **opts)
        run = predict(model, Plan(batch=3), requests=trace, block=16,
                      prefill_chunk_size=512, max_num_batched_tokens=768,
                      target_ttft_ms=19.5, target_tpot_ms=8, **opts)
        yield dict(mode=mode, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms,
                   output_tps=r.output_tps, mixed_max_ttft_ms=run.metrics["ttft_ms"]["max"],
                   mixed_max_itl_ms=run.metrics["itl_ms"]["max"],
                   mixed_slo_attainment=run.joint_slo["attainment"])


def write(name, rows):
    with (root/name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    write("b200-roofline.csv", list(sweep()))
    candidates = gemm_candidates(260, 5120, 34816, gpu.hardware(), profile)
    tiles = []
    for entry in candidates:
        tile = entry.pop("tile")
        times = entry.pop("resource_us")
        tiles.append(dict(**tile, **entry, **{k+"_us": v for k, v in times.items()}))
    write("b200-tiles.csv", tiles)
    (root/"b200-execution.json").write_text(json.dumps(asdict(profile), indent=2)+"\n", encoding="utf8")
