"""Export B200 inter-token latencies and per-operation means for 8192 -> 1024."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean

from ifsim import DEVICES, Model, predict


def main():
    root = Path(__file__).resolve().parent
    model = Model.from_hf(root)
    device = DEVICES["b200"]
    prompt, output = 8192, 1024
    report = predict(model, device=device, prompt=prompt, output=output, exact_decode=True)
    steps = []
    elapsed = report.ttft_ms
    for i in range(1, output):
        # A two-output request isolates exactly one Decode at the given history.
        history = prompt+i-1
        step = predict(model, device=device, prompt=history, output=2)
        elapsed += step.tpot_ms
        steps.append([i, i+1, history, step.tpot_ms, step.decode_ms["attention"], elapsed])
    assert isclose(mean(s[3] for s in steps), report.tpot_ms)
    assert isclose(elapsed, report.ttft_ms + (output-1)*report.tpot_ms)
    with (root / "b200-8192-1024-steps.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Decode 步", "输出 Token 序号", "历史长度", "单步 ms",
                         "16 层注意力核心 ms", "含首 Token 累计 ms"])
        writer.writerows(steps)
    ops = sorted(report.decode_ms.items(), key=lambda p: -p[1])
    assert isclose(sum(t for _, t in ops), report.tpot_ms)
    with (root / "b200-8192-1024-ops.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["算子", "每步全层平均 FLOPs", "每步全层平均 HBM 字节",
                         "每步全层平均 μs", "占比 %", "1023 步累计 ms"])
        for name, ms in ops:
            if ms:
                writer.writerow([name, report.decode_work[name+".flops"],
                                 report.decode_work[name+".hbm_bytes"], ms*1000,
                                 100*ms/report.tpot_ms, ms*(output-1)])
    print(f"TTFT {report.ttft_ms:.4f} ms, TPOT {report.tpot_ms:.6f} ms, total {elapsed:.3f} ms")


if __name__ == "__main__":
    main()
