"""Reproduce the context schedule comparisons from the handbook."""
from pathlib import Path
import json

from ifsim import DEVICES, Model, Plan, Request, Topology, predict, search

ROOT = Path(__file__).resolve().parent
DEVICE = DEVICES["b200"]


def compare():
    dense = Model.from_hf(ROOT/"qwen3-8b")
    hybrid = Model.from_hf(ROOT/"qwen3.8-27b")
    sparse = Model.from_hf(ROOT/"deepseek-v32")
    layouts = search(dense, 4, batches=[1], cp_sizes=[4], prompt=8192, output=2,
                     device=DEVICE, cp_algorithms=["ring","contiguous","zigzag","ulysses"],
                     ring_overlaps=[0,.8])
    dsa = predict(sparse, Plan(tp=8,ep=4,cp=2), prompt=256, output=4,
                  device=DEVICE, prefill_chunk_size=128, attention_backend="paged")
    handoff = search(hybrid, 2, batches=[1], cp_sizes=[2], device=DEVICE,
                     cp_algorithms=["ring","handoff"], prompt=8192, output=1024)
    ranks = search(dense, 8, batches=[1], tp_sizes=[2], pp_sizes=[1], cp_sizes=[4],
                   prompt=8192, output=2, device=DEVICE, topology=Topology(4,100,50),
                   rank_orders=["tp_first","cp_first"])
    replay = predict(dense, Plan(batch=2,cp=2), requests=[Request("a",16,4),Request("b",160,2)],
                     device=DEVICE, cp_algorithm="auto", cp_chunk_sizes=[32,64],
                     cuda=dict(cuda_graph=True,graph_pool="private"), target_ttft_ms=2000,
                     target_tpot_ms=30)
    for group, results in (("layouts", layouts), ("sparse", [dsa]), ("hybrid", handoff), ("ranks", ranks)):
        for r in results:
            yield dict(group=group, cards=r.plan.cards, **r.execution["context"],
                       fits=r.fits, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms,
                       hidden_ms=r.prefill_work.get("ring_hidden_ms", 0),
                       topk_bytes=r.prefill_work.get("cp_topk_gather_bytes", 0))
    for step, item in enumerate(replay.timeline, 1):
        yield dict(group="replay", step=step, tokens=item["tokens"], layout=item["cp_layout"],
                   ms=item["ms"], cap=item["cp_chunk"]["cap"], candidates_ms=item["cp_candidates_ms"])


if __name__ == "__main__":
    print(json.dumps(list(compare()), indent=2))
