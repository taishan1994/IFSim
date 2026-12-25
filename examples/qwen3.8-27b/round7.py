"""Reproduce round 7, check the leaf timings, export CSV and refresh the docs tables."""
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path

from ifsim import DEVICES, Model, Plan, predict, rmsnorm
from ifsim.blocks import Op, lm_head, packed_layer, vocab_parallel_embedding
from ifsim.continuous import Lane

root = Path(__file__).resolve().parent
model = Model.from_hf(root)
device = DEVICES["b200"]
hw = device.hardware()
trace = json.loads((root / "arrivals.json").read_text())
row = predict(model, Plan(batch=2), device=device, requests=trace, block=16,
              prefill_chunk_size=512, max_num_batched_tokens=768,
              scheduling_policy="priority").timeline[6]
lanes = [Lane(**x) for x in row["lanes"]]
assert lanes == [Lane("A", 1028, 1, True, True, 0), Lane("B", 0, 259, False, True, 258)]
groups = {
    "输入": "embedding input_norm",
    "GDN": "gdn_qkv gdn_z gdn_a gdn_b conv1d gdn_gate qk_l2 delta_step delta_chunk gated_norm gdn_out",
    "Gated GQA": "qz_kv qk_norm_rope attention cache_store sigmoid_mul out",
    "残差与 FFN": "add_norm gate_up silu_mul down",
    "输出": "lm_head",
}


def breakdown(batch):
    t = sum(x.query for x in batch)
    h, v = model.hidden, model.vocab
    items = [(op, 1) for op in vocab_parallel_embedding(t, h, v)]
    items.append((Op("input_norm", rmsnorm(t, h)), 1))
    for kind, count in Counter(model.layer_types).items():
        ops = packed_layer(model, Plan(), kind, batch, 2, 2, "maximum",
                           chunk=64, detailed=True, fused=True)
        items.extend((op, count) for op in ops)
    items.extend((op, 1) for op in lm_head(sum(x.emit for x in batch), h, v))
    totals = Counter()
    calls = Counter()
    for op, count in items:
        if not op.work.on(hw).us:
            continue
        lane = ("A" if op.span[2] else "B") if op.span else "合批"
        calls[op, lane] += count
        totals[op.name] += count*op.work.on(hw).us
    return calls, totals


calls, totals = breakdown(lanes)
a, b = [breakdown([lane])[1] for lane in lanes]
assert set(totals) == set(" ".join(groups.values()).split())
for key, value in row["ops_ms"].items():
    assert isclose(totals[key], value*1000)
assert isclose(sum(totals.values()), row["ms"]*1000)
header = "group op lane M K N engine flops bytes compute_us memory_us time_us count total_us"
records = []
markdown = []
for group, names in groups.items():
    names = names.split()
    markdown += [f"### {group} · {sum(totals[n] for n in names):.3f} µs", "",
                 "| 算子 | 路径 | 单次 FLOPs | 单次字节 | 计算 µs | 访存 µs | 次数 | 合计 µs |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        for (op, lane), count in calls.items():
            if op.name != name:
                continue
            w = op.work
            estimate = w.on(hw)
            c, m = estimate.compute_s*1e6, estimate.memory_s*1e6
            us = estimate.us*count
            shape = op.shape[:3] or ("", "", "")
            engine = "S" if w.scalar else "T" if w.flops else "-"
            records.append([group, name, lane, *shape, engine, w.flops, w.hbm_bytes,
                            c, m, estimate.us, count, us])
            markdown.append(f"| `{name}` | {lane} | {w.flops:,.0f} | {w.hbm_bytes:,.0f} | "
                            f"{c:.5f} | {m:.5f} | {count} | {us:.5f} |")
    markdown.append("")
markdown += ["### 固定本轮输入，分开执行和合批执行的差额", "",
             "| 算子 | A 单跑 µs | B 单跑 µs | 合批 µs | 节省 µs |", "|---|---:|---:|---:|---:|"]
for key in [" ".join(groups.values()).split(), [None]]:
    for name in key:
        x, y, z = [d[name] if name else sum(d.values()) for d in (a, b, totals)]
        markdown.append(f"| {name or '**合计**'} | {x:.4f} | {y:.4f} | {z:.4f} | {x+y-z:.4f} |")
        print(name, x, y, z, x+y-z)

with (root / "round7.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(header.split())
    writer.writerows(records)

doc = root.parents[1] / "docs/round7.md"
prefix, sep, _ = doc.read_text(encoding="utf8").partition("<!-- round7 -->")
assert sep
doc.write_text(prefix+sep+"\n\n"+"\n".join(markdown)+"\n", encoding="utf8")
