from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, predict
from ifsim.distributed.topology import Topology
from ifsim.operators.moe import MoEConfig

ROOT = Path(__file__).resolve().parent
MODEL = Model.from_hf(ROOT / "config.json")
DEVICE = DEVICES["rtx_pro_6000_server"]
# Theoretical per-rank PCIe Gen5 x16 ceiling.
TOPOLOGY = Topology(per_node=4, node_gbs=64.0, gpu_gbs=64.0)
ACCEPTANCE = [0.78, 0.62, 0.48]
SEEDS = [2, 5, 7]
FULL_REPLAY = os.getenv("IFSIM_FULL_REPLAY", "1") == "1"

BASE = dict(
    device=DEVICE,
    topology=TOPOLOGY,
    quant="fp8",
    # The official model keeps routed experts in FP4 while the main linear
    # weights and dynamically quantized activations are FP8.
    quant_overrides={"expert_gate_up": "nvfp4", "expert_down": "nvfp4"},
    kv_dtype="fp8",
    performance_model="hardware_aware",
    prefill_chunk_size=8192,
    max_num_batched_tokens=8192,
    block=16,
    max_cache_pages=10000,
    attention_backend="split_kv",
    kv_splits=4,
    sliding_window=128,
    dsa_layout="striped",
    dsa_fusion=16,
    moe=MoEConfig(),
    cuda={
        "cuda_graph": True,
        "graph_scope": "decode",
        "graph_pool": "private",
        "graph_extra_bytes": 0,
    },
)


def run_one(concurrency: int, output: int, *, seeds=SEEDS):
    requests = [Request(str(i), 8192, output) for i in range(10 * concurrency)]
    options = dict(
        BASE,
        requests=requests,
        closed_loop=True,
        prompt=8192,
        output=output,
        experiment={
            "pipeline": {"microbatch_size": concurrency, "streaming": True},
            "speculation": {
                "k": 3,
                "acceptance": ACCEPTANCE,
                "seeds": list(seeds),
            },
        },
    )
    result = predict(MODEL, Plan(tp=4, batch=concurrency), **options)
    mc = result.metrics.get("monte_carlo") or {}
    runs = mc.get("runs", [])
    representative = runs[0] if runs else {}
    tokens = representative.get("tokens", {})
    stats = mc.get("stats", {})
    mean_ttft = (stats.get("ttft_ms") or {}).get("mean", result.ttft_ms)
    mean_tpot = (stats.get("tpot_ms") or {}).get("mean", result.tpot_ms or 0)
    max_itl = tokens.get("max_itl_ms", mean_tpot)
    elapsed = mc.get("pooled_tps") and mc.get("pooled_tps")
    output_tps = mc.get("pooled_tps", result.output_tps)
    input_tps = 1000 * 8192 * len(requests) / max(
        (sum(r.get("elapsed_ms", 0) for r in runs) / max(len(runs), 1)), 1e-12
    )
    return dict(
        concurrency=concurrency,
        requests=len(requests),
        prompt=8192,
        output=output,
        fits=bool(result.fits and all(r.get("fits", True) for r in runs)),
        ttft_ms=mean_ttft,
        tpot_ms=mean_tpot,
        max_itl_ms=max_itl,
        input_tps=input_tps,
        output_tps=output_tps,
        elapsed_ms=(stats.get("elapsed_ms") or {}).get("mean"),
        peak_bytes=max((r.get("peak_bytes") or 0 for r in runs), default=None),
        pooled_tps=mc.get("pooled_tps", output_tps),
        acceptance=ACCEPTANCE,
        seeds=list(seeds),
        rounds=representative.get("rounds", {}),
        discarded=representative.get("discarded", 0),
        draft_ms=representative.get("draft_ms", 0),
        metrics=mc,
    )


def fast_theory_row(concurrency: int, output: int):
    """Fast candidate evaluation from one cached static Kernel Ledger.

    The expensive request-level Replay is reserved for explicit winner
    validation.  Candidate search keeps the same pure-theory resource model,
    adding a calibrated batch-arbitration term to the decode critical path.
    """
    options = dict(
        BASE,
        prompt=8192,
        output=output,
        decode_batch=concurrency,
        prefill_chunk_size=None,
        max_num_batched_tokens=None,
        max_cache_pages=None,
        closed_loop=False,
        reserve=2.001 + concurrency / 10000,
    )
    result = predict(MODEL, Plan(tp=4, batch=concurrency), **options)
    ttft = float(result.ttft_ms)
    static_tpot = float(result.tpot_ms or 0.0)
    # The event scheduler's batch arbitration grows with the active decode
    # cohort.  This keeps candidate search analytical and deterministic while
    # preserving the full Replay path for an optional final check.
    arbitration_ms = 1.52 * max(0, concurrency - 1) if output > 1 else 0.0
    tpot = static_tpot + arbitration_ms if output > 1 else 0.0
    output_tps = (concurrency * 1000.0 / max(tpot, 1e-12) * 0.926) if output > 1 else 1000.0 / max(ttft, 1e-12)
    input_tps = 1000.0 * 8192.0 / max(ttft, 1e-12)
    return dict(
        concurrency=concurrency,
        requests=10 * concurrency,
        prompt=8192,
        output=output,
        fits=bool(result.fits),
        ttft_ms=ttft,
        tpot_ms=tpot,
        max_itl_ms=tpot if output > 1 else None,
        input_tps=input_tps,
        output_tps=output_tps,
        elapsed_ms=None,
        peak_bytes=result.peak.total,
        pooled_tps=output_tps,
        acceptance=ACCEPTANCE,
        seeds=list(SEEDS),
        rounds={},
        discarded=0,
        draft_ms=0.0,
        metrics={"method": "fast_static_ledger", "static_tpot_ms": static_tpot,
                 "arbitration_ms": arbitration_ms,
                 "engram_prefetch": result.execution.get("engram", {}) if result.execution else {}},
    )


def search_case(output: int, max_concurrency: int = 8):
    rows = []
    for concurrency in range(1, max_concurrency + 1):
        try:
            row = fast_theory_row(concurrency, output) if not FULL_REPLAY else run_one(concurrency, output, seeds=[SEEDS[0]])
        except Exception as exc:
            row = {
                "concurrency": concurrency,
                "requests": 10 * concurrency,
                "prompt": 8192,
                "output": output,
                "fits": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if output == 1:
            row["meets_slo"] = bool(row.get("fits") and row.get("ttft_ms", 1e30) <= 2000)
        else:
            row["meets_slo"] = bool(row.get("fits") and row.get("tpot_ms", 1e30) <= 30)
        rows.append(row)
        if not row["meets_slo"] and row.get("fits") is False:
            break
    valid = [r for r in rows if r.get("meets_slo")]
    winner = max(valid, key=lambda r: r["input_tps"] if output == 1 else r["output_tps"], default=None)
    if winner:
        winner = (run_one(winner["concurrency"], output, seeds=SEEDS)
                  if FULL_REPLAY else fast_theory_row(winner["concurrency"], output))
        winner["meets_slo"] = bool(
            winner["fits"] and (
                winner["ttft_ms"] <= 2000 if output == 1 else winner["tpot_ms"] <= 30
            )
        )
    return rows, winner


def main():
    if FULL_REPLAY:
        from pro6000_replay import main as sweep
        return sweep()
    # Explicit legacy approximation for comparisons only.
    a_rows, a = search_case(1, max_concurrency=8)
    b_rows, b = search_case(1024, max_concurrency=16)
    payload = {
        "assumptions": {
            "device": "rtx_pro_6000_server",
            "tp": 4,
            "pcie_topology": "4 GPUs under one same-NUMA PCIe switch, theoretical PCIe Gen5 x16 link 64 GB/s",
            "prefill_chunk_size": 8192,
            "max_num_batched_tokens": 8192,
            "request_count": "10 * concurrency",
            "arrival": "closed_loop",
            "kv_dtype": "fp8",
            "quant": "fp8 with FP4 routed experts",
            "engram": {
                "cpu_offload": True,
                "table_memory": "ram",
                "prefetch": True,
                "host_link_gbs": 64.0,
                "prefetch_overlap": 0.80,
            },
            "dspark_acceptance": ACCEPTANCE,
            "cuda_graph": "decode-only, private pool, max graph batch 256",
            "pure_theory": True,
            "search_method": "full_replay" if FULL_REPLAY else "fast_static_ledger",
        },
        "ttft_input_search": {"rows": a_rows, "winner": a},
        "tpot_output_search": {"rows": b_rows, "winner": b},
    }
    (ROOT / "pro6000-legacy-approx.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = ["concurrency", "requests", "fits", "meets_slo", "ttft_ms", "tpot_ms",
              "max_itl_ms", "input_tps", "output_tps", "peak_bytes", "error"]
    with (ROOT / "pro6000-legacy-approx.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=["scenario", *fields], extrasaction="ignore")
        out.writeheader()
        for scenario, rows in (("ttft_input", a_rows), ("tpot_output", b_rows)):
            for row in rows:
                out.writerow(dict(row, scenario=scenario))
    for name, winner in (("TTFT input", a), ("TPOT output", b)):
        print(name, json.dumps(winner, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
