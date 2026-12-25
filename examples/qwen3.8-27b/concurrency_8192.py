"""B200 BF16, 8192 in / 1024 out. Run from the repo with IFSim installed."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, Plan, Request, predict

ROOT = Path(__file__).resolve().parent
MODEL = Model.from_hf(ROOT)
PROMPT, OUTPUT, WAVES = 8192, 1024, 10
OPTS = dict(device=DEVICES["b200"], prefill_chunk_size=8192, target_ttft_ms=2000,
            target_tpot_ms=30, dtype="bf16", kv_dtype="bf16", block=1, reserve=2)


def scan():
    # The unchunked compute floor eliminates candidates that cannot even
    # finish the first C prompts in the TTFT budget at peak tensor throughput.
    first = predict(MODEL, requests=[Request("0", PROMPT, OUTPUT)], **OPTS)
    lower_ms = first.timeline[0]["work"]["flops"] / (OPTS["device"].bf16*1e9)
    ceiling = int(OPTS["target_ttft_ms"]/lower_ms)
    for c in range(1, ceiling+1):
        trace = [Request(str(i), PROMPT, OUTPUT) for i in range(WAVES*c)]
        result = predict(MODEL, Plan(batch=c), requests=trace, closed_loop=True, **OPTS)
        assert len(result.requests) == len(trace)
        assert sorted(j["completion_ms"] for j in result.requests)[:-c] == [
            j["arrival_ms"] for j in result.requests[c:]]
        assert sum(s["tokens"] for s in result.timeline) == (
            len(trace)*(PROMPT+OUTPUT-1)+result.recomputed_tokens)
        yield dict(concurrency=c, requests=len(trace), passed=result.joint_slo["met"],
                   max_ttft_ms=result.metrics["ttft_ms"]["max"],
                   max_itl_ms=result.metrics["itl_ms"]["max"],
                   elapsed_s=result.elapsed_ms/1000,
                   input_tps=len(trace)*PROMPT*1000/result.elapsed_ms,
                   output_tps=result.output_tps, tpot_ms=result.tpot_ms,
                   peak_round_tokens=max(s["tokens"] for s in result.timeline),
                   missed_first=result.ttft_slo["missed"], missed_gaps=result.tpot_slo["missed"])


if __name__ == "__main__":
    results = []
    for row in scan():
        print(row, flush=True)
        results.append(row)
    with (ROOT / "b200-concurrency-8192.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
