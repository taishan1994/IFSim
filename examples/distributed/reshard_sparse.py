"""Compare sparse layouts on the same imported cache. No GPU required."""
import csv
import json
from pathlib import Path

from ifsim import DEVICES, SYSTEMS, Model, Plan, search

ROOT = Path(__file__).resolve().parent


def compare():
    model = Model.from_hf(ROOT/"deepseek-v32")
    source = Plan(**json.loads((ROOT/"kv-source.json").read_text()))
    results = search(model, 16, device=DEVICES["b200"], topology=SYSTEMS["b200_sxm"].topology(),
                     tp_sizes=[2], pp_sizes=[1], dp_sizes=[1], ep_sizes=[2],
                     cp_sizes=[2], pcp_sizes=[2], dcp_sizes=[2], batches=[1],
                     prompt=4352, output=16, quant="int4", block=16,
                     kv_source=source, cached_tokens=4096, reshard_startup_us=2,
                     attention_backend="split_kv", kv_splits=2,
                     dsa_layout="striped", dsa_fusion_sizes=[1, 4, 8],
                     dsa_fusion_modes=["streaming", "materialized"], dsa_sort="radix",
                     dsa_transaction_bytes=256, dsa_gather_latency_ns=100,
                     dsa_gather_parallelism=32, dsa_barrier_ns=20)
    for r in results:
        a, e, w = r.execution["attention"], r.execution["reshard"], r.prefill_work
        yield dict(mode=a["dsa_fusion_mode"], fusion=a["dsa_fusion"], payload=e["bytes"],
                   tx=e["max_send_bytes"], rx=e["max_receive_bytes"], transfer_ms=e["ms"],
                   loaded=w["attention_kv_loaded_rows"], saved=w["attention_fusion_saved_rows"],
                   segments=w["attention_gather_segments"], gather_us=w["attention_gather_latency_us"],
                   ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms)


if __name__ == "__main__":
    rows = list(compare())
    with (ROOT/"b200-reshard-sparse.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
