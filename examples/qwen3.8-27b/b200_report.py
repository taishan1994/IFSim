"""Run from an installed IFSim checkout to reproduce the 8192 → 1 report."""
import csv
from pathlib import Path
from math import isclose

from ifsim import DEVICES, Model, Plan, predict
from ifsim.blocks import layer, layer_groups, lm_head, vocab_parallel_embedding, Op
from ifsim.kernels import rmsnorm

ROOT = Path(__file__).resolve().parent
S = 8192


def report():
    m = Model.from_hf(ROOT)
    device = DEVICES["b200"]
    hw = device.hardware()
    r = predict(m, prompt=S, output=1, device=device)
    groups = [("输入", 1, list(vocab_parallel_embedding(S, m.hidden, m.vocab)) +
               [Op("input_norm", rmsnorm(S, m.hidden))])]
    for kind, count in layer_groups(m):
        groups.append(("GDN" if kind == "linear_attention" else "Gated GQA",
                       count, list(layer(m, Plan(), kind, S, False, 2, 2))))
    groups.append(("输出", 1, list(lm_head(1, m.hidden, m.vocab))))
    ops = {}
    for group, count, items in groups:
        for op in items:
            if not op.work.on(hw).seconds:
                continue
            label = {"add_norm": "残差与归一化", "gate_up": "FFN",
                     "silu_mul": "FFN", "down": "FFN"}.get(op.name, group)
            old, work, calls = ops.get(op.name, (label, op.work, 0))
            assert old == label and work == op.work
            ops[op.name] = label, work, calls+count
    rows = []
    for name, (group, work, calls) in ops.items():
        cost = work.on(hw)
        ms = cost.us*calls/1000
        assert isclose(ms, r.prefill_ms[name])
        rows.append([group, name, calls, work.flops, work.hbm_bytes,
                     cost.compute_s*1e6, cost.memory_s*1e6, cost.us, ms, ms*100/r.ttft_ms,
                     "计算" if cost.bottleneck == "compute" else "带宽"])
    assert isclose(sum(row[8] for row in rows), r.ttft_ms)
    return r, sorted(rows, key=lambda row: -row[8])


if __name__ == "__main__":
    r, rows = report()
    header = ["模块", "算子", "次数", "单次 FLOPs", "单次 HBM 字节", "计算 μs", "访存 μs",
              "单次 μs", "累计 ms", "占比 %", "瓶颈"]
    with (ROOT / "b200-8192-1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print("TTFT ms", r.ttft_ms)
    for row in rows:
        print(row[0], row[1], row[2], *(round(v, 4) for v in row[5:-1]), row[-1])
    for group in dict.fromkeys(row[0] for row in rows):
        ms = sum(row[8] for row in rows if row[0] == group)
        print(group, ms, ms*100/r.ttft_ms)
