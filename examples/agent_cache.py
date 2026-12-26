"""Reproduce the four-turn agent trace and six theoretical cache candidates."""

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from ifsim import DEVICES, Model, PDConfig, Plan, PrefixCacheConfig, Request, predict

ROOT = Path(__file__).resolve().parent


def turns():
    return [
        Request("plan", 1024, 17, token_ids=list(range(1024)), generated_ids=list(range(2000, 2017))),
        Request(
            "tool-a",
            239,
            9,
            parent_id="plan",
            think_ms=2,
            token_ids=[21] * 239,
            generated_ids=list(range(200, 209)),
        ),
        Request("tool-b", 239, 9, parent_id="plan", think_ms=2, token_ids=[34] * 239),
        Request("reply", 247, 16, parent_id="tool-a", think_ms=4, token_ids=[43] * 247),
    ]


def compare():
    model = Model.from_hf(ROOT / "qwen3.8-27b")
    pd = PDConfig(**json.loads((ROOT / "agent-pd.json").read_text()))
    base = PrefixCacheConfig(**json.loads((ROOT / "agent-cache.json").read_text()))
    for threshold in (None, 1):
        for policy in ("reuse", "fastest", "deadline"):
            cfg = replace(base, replicate_after=threshold, read_policy=policy)
            result = predict(
                model,
                Plan(batch=3),
                pd=pd,
                device=DEVICES["h200"],
                requests=turns(),
                prefix_cache=cfg,
                prefill_chunk_size=256,
                target_ttft_ms=45,
                target_tpot_ms=80,
            )
            metrics = result.metrics
            cache = metrics["prefix_cache"]
            yield {
                "replicate": bool(threshold),
                "policy": policy,
                "elapsed_ms": result.elapsed_ms,
                "hit_tokens": cache["hit_tokens"],
                "recomputed_tokens": cache["recomputed_tokens"],
                "replica_bytes": cache["replica_bytes"],
                "overlap_ms": cache["pd_overlap_ms"],
                "ttft_max_ms": metrics["ttft_ms"]["max"],
                "gap_max_ms": metrics["max_gap_ms"]["max"],
                "missed": len(result.joint_slo["missed_ids"]),
                "goodput_tps": metrics["goodput_tps"],
            }


if __name__ == "__main__":
    rows = list(compare())
    with (ROOT / "agent-cache.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Keep the expanded token arrays out of the repository.
    with (ROOT / "agent-turns.generated.json").open("w", encoding="utf8") as f:
        json.dump([asdict(r) for r in turns()], f)
