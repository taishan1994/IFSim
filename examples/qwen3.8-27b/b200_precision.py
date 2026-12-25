"""Use the general planner for each precision, plus a BF16 head comparison."""
import csv
from pathlib import Path

from ifsim import DEVICES, Model, predict

ROOT = Path(__file__).resolve().parent
PROMPT, OUTPUT = 8192, 1024
FORMATS = ("BF16", "FP8", "INT8", "INT4", "NVFP4")


def compare():
    model = Model.from_hf(ROOT)
    results = []
    for kind in FORMATS:
        opts = dict(device=DEVICES["b200"], quant=kind.lower())
        r = predict(model, prompt=PROMPT, output=OUTPUT, exact_decode=True, **opts)
        mixed = predict(model, prompt=PROMPT, output=OUTPUT, exact_decode=True,
                        quant_overrides={"lm_head": "bf16"}, **opts)
        first = predict(model, prompt=PROMPT, output=2, **opts)
        last = predict(model, prompt=PROMPT+OUTPUT-2, output=2, **opts)
        avg = r.tpot_ms
        work = r.decode_work
        ref = results[0][5] if results else avg
        results.append([kind, work["matrix_payload_bytes"], work["matrix_scales_bytes"],
                        work["hbm_bytes"]-work["matrix_bytes"], first.tpot_ms, avg, last.tpot_ms,
                        1000/avg, ref/avg, 100*(1-avg/ref), avg*(OUTPUT-1)/1000, mixed.tpot_ms])
    return results


if __name__ == "__main__":
    rows = compare()
    with (ROOT / "b200-8192-1024-precision.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["权重格式", "线性权重字节", "缩放字节", "平均其他字节", "首步 ms",
                         "平均 TPOT ms", "末步 ms", "Decode token/s", "相对 BF16 加速",
                         "TPOT 降幅 %", "Decode 总秒", "保留 BF16 LM Head 时 TPOT ms"])
        for row in rows:
            writer.writerow(row)
            print(*row)
