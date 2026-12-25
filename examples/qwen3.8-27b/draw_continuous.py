"""Run with Pillow and IFSim. Set FONT_DIR to a folder with msyh.ttc and msyhbd.ttc."""
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ifsim import DEVICES, Model, Plan, predict

base = Path(__file__).resolve().parent
requests = json.loads((base / "arrivals.json").read_text(encoding="utf8"))
model = Model.from_hf(base)
gpu = DEVICES["b200"]
result = predict(model, Plan(batch=2), requests=requests, device=gpu,
                 scheduling_policy="priority", block=16, prefill_chunk_size=512,
                 max_num_batched_tokens=768)
rows = result.timeline
r = rows[6]
assert [x["query"] for x in r["lanes"]] == [1, 259] and r["logits_rows"] == 2
ops = r["ops_ms"]
navy, muted, white = "#102A45", "#526980", "#FFFFFF"
teal, blue, red, gold, gray = "#007D76", "#335CC1", "#BE4828", "#A5680F", "#E2EAF2"
S = 2
img = Image.new("RGB", (1560*S, 1370*S), "#F2F6FA")
d = ImageDraw.Draw(img)
fonts = Path(os.getenv("FONT_DIR", "C:/Windows/Fonts"))


def label(x, y, value, size=24, color=navy, bold=False, anchor="lm"):
    font = ImageFont.truetype(str(fonts / ("msyhbd.ttc" if bold else "msyh.ttc")), size*S)
    d.text((x*S, y*S), str(value), font=font, fill=color, anchor=anchor)


def rect(x, y, w, h, color=white, rad=0):
    d.rounded_rectangle((x*S, y*S, (x+w)*S, (y+h)*S), rad*S, fill=color)


def section(y, index, title):
    rect(68, y-20, 56, 40, navy, 10)
    label(96, y, index, 22, white, True, "mm")
    label(142, y, title, 30, navy, True)


rect(0, 0, 1560, 155, navy)
label(62, 51, "Continuous Batching 如何算出每轮耗时？", 44, white, True)
label(64, 113, "Qwen3.8-27B    /    单卡 B200    /    BF16    /    并发 2    /    每轮最多 768 行    /    每请求分块上限 512 行", 24, "#C6D9EC")
label(1495, 50, "IFSim   1.5", 28, "#70E4D5", True, "rm")
rect(36, 181, 1488, 454, white, 22)
section(227, "01", "每轮开始时，从已到达的请求中最多选两条")
for x, name, color in [(868, "排队", gray), (993, "Prefill", teal), (1135, "Decode", blue), (1297, "抢占后恢复", red)]:
    rect(x, 216, 28, 22, color, 4)
    label(x+37, 227, name, 21, muted)
left = 288
scale = 1190/result.elapsed_ms
pos = lambda t: left + t*scale
label(70, 284, "请求    输入 / 输出", 21, muted)
for i, row in enumerate(rows):
    x, end = pos(row["start_ms"]), pos(row["end_ms"])
    label((x+end)/2, 283, f"R{i+1}", 20, red if i == 6 else muted, True, "mm")
    rect(x, 303, 1, 222, gray)
rect(pos(r["start_ms"]), 302, scale*r["ms"], 223, "#FFE6DA")
for i, job in enumerate(result.requests):
    y = 331+55*i
    name = job["id"]
    label(72, y, name, 26, navy, True)
    label(125, y, f'{job["prompt"]} / {job["output"]}', 23, muted)
    rect(pos(job["arrival_ms"]), y-18, scale*job["latency_ms"], 36, gray, 5)
    for row in rows:
        for lane in row["lanes"]:
            if lane["id"] != name:
                continue
            color = red if lane["replay"] else blue if lane["decode"] else teal
            x, w = pos(row["start_ms"]), scale*row["ms"]
            rect(x+1, y-18, w-2, 36, color, 5)
            label(x+w/2, y, lane["query"], 20, white, True, "mm")
for i in (0, 2, 4, 6, 7, 9, 11, 13):
    t = rows[i]["start_ms"] if i < len(rows) else result.elapsed_ms
    label(pos(t), 544, f"{t:.2f}", 19, muted, False, "mm")
label(70, 544, "时间（ms）", 20, muted)
label(70, 593, "格内数字为本轮处理的行数。C 在 39 ms 到达，45.08 ms 抢占 B，58.84 ms 完成。B 随即恢复，D 继续排队。", 23, navy)
rect(36, 655, 1488, 342, white, 22)
section(704, "02", "放大第 7 轮：先确定输入形状，再计算每个算子")
label(1476, 704, f'{r["start_ms"]:.2f} – {r["end_ms"]:.2f} ms', 26, red, True, "rm")
rect(68, 751, 598, 203, "#F0F5FD", 16)
label(92, 786, "A   Decode", 24, blue, True)
label(306, 786, "历史 1,028 行，新增 1 行", 22)
label(92, 833, "B   恢复", 24, red, True)
label(306, 833, "重算 258 行，再处理 1 行", 22)
rect(92, 860, 542, 2, "#CFDDEE")
label(92, 892, "共享投影 M = 1 + 259 = 260 行", 25, navy, True)
label(92, 933, "注意力和 GDN 分请求算，LM Head 只算 2 行", 21, muted)
label(705, 850, "→", 40, muted, True, "mm")
m, k, n = r["tokens"], model.hidden, 2*model.intermediate
comp = 2*m*k*n / (gpu.bf16*1e9)
mem = 2*(k*n+m*(k+n)) / (gpu.bandwidth*1e6)
assert abs(max(comp, mem)*model.layers-ops["gate_up"]) < 1e-8
label(755, 779, "以每层 FFN 的 Gate + Up 投影为例", 26, navy, True)
label(755, 823, f"M = {m}      K = {k:,}      N = {n:,}      BF16 每元素 2 字节", 22, muted)
label(755, 865, f"计算时间    2MKN ÷ 2,250 TFLOP/s = {comp*1000:.2f} μs", 23)
label(755, 908, f"访存时间    2(KN + MK + MN) ÷ 7.7 TB/s = {mem*1000:.2f} μs", 23)
label(755, 951, f'每层取较大值，64 层合计 {ops["gate_up"]:.3f} ms', 24, teal, True)
rect(36, 1017, 1488, 317, white, 22)
section(1067, "03", "逐算子取计算与访存时间的较大值，再串行相加")
groups = [
    ("SwiGLU FFN", teal, "gate_up down silu_mul"),
    ("GDN", blue, "gdn_qkv gdn_z gdn_a gdn_b gdn_gate qk_l2 gated_norm gdn_out conv1d delta_step delta_chunk"),
    ("Gated GQA", "#8156AF", "qz_kv qk_norm_rope sigmoid_mul out attention cache_store"),
    ("LM Head", gold, "lm_head"),
    ("其他", "#647B90", "embedding input_norm add_norm"),
]
x = 68
for i, (name, color, keys) in enumerate(groups):
    ms = sum(ops[key] for key in keys.split())
    width = 1424*ms/r["ms"]
    rect(x, 1112, width-2, 38, color, 4)
    if width > 200:
        label(x+width/2, 1131, f'{ms/r["ms"]:.1%}', 21, white, True, "mm")
    x += width
    at = [68, 432, 693, 1011, 1290][i]
    rect(at, 1175, 18, 18, color, 4)
    label(at+27, 1184, f"{name}  {ms:.3f} ms", 21, navy, True)
assert abs(x-1492) < 0.001
rect(68, 1224, 1424, 82, navy, 14)
label(95, 1265, f'第 7 轮耗时  {r["ms"]:.3f} ms', 28, "#70E4D5", True)
label(504, 1265, f'→   时钟推进到 {r["end_ms"]:.2f} ms    →   A、B 各输出 1 个 Token    →   重新调度', 25, white, True)
img.resize((2340, 2055), Image.Resampling.LANCZOS).save(base.parents[1] / "docs/continuous-b200.png")
