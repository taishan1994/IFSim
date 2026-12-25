"""Draw the single-request B200 graph from the checked IFSim timing export."""
import csv
from pathlib import Path
from html import escape

base = Path(__file__).resolve().parent
with (base / "b200-8192-1.csv").open(encoding="utf-8-sig") as f:
    data = {r[1]: (float(r[7]), float(r[8])) for r in list(csv.reader(f))[1:]}
total = sum(t for _, t in data.values())
seen = set()
ink, gray, edge = "#122942", "#455e75", "#647e94"
teal, blue, orange = "#006c64", "#364fb5", "#ac480c"
out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1880" viewBox="0 0 1600 1880">',
       '<title>Qwen3.8-27B · B200 单卡推理耗时</title>',
       '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#647e94"/></marker></defs>']
add = out.append


def rect(x, y, w, h, fill, radius=14, border="none"):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{border}" stroke-width="1.6"/>')


def text(x, y, s, size=22, color=ink, weight=400, align="middle"):
    add(f'<text x="{x}" y="{y}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{align}">{escape(str(s))}</text>')


def arrow(d, tip=True):
    marker = 'marker-end="url(#a)"' if tip else ''
    add(f'<path d="M{d}" stroke="{edge}" fill="none" stroke-width="2.3" stroke-linejoin="round" {marker}/>')


def op(x, y, w, name, key, color=ink):
    seen.add(key)
    us, ms = data[key]
    rect(x, y, w, 83, "white", 12, "#c7d5df")
    text(x+w/2, y+32, name, 22 if w >= 235 else 19, color, 700)
    text(x+w/2, y+64, f"{us:,.3f} / {ms:.3f}", 21 if w >= 235 else 17, ink)


def subtotal(keys):
    return sum(data[k][1] for k in keys)


gdn = subtotal("gdn_qkv gdn_z gdn_a gdn_b conv1d gdn_gate qk_l2 delta_chunk gated_norm gdn_out".split())
gqa = subtotal("qz_kv qk_norm_rope attention sigmoid_mul out".split())
ffn = subtotal(["gate_up", "silu_mul", "down"])
norm = data["add_norm"][1]
seen.add("add_norm")
rect(0, 0, 1600, 1880, "#f5f8fb", 0)
rect(0, 0, 1600, 164, ink, 0)
text(58, 47, "IFSim    /    PREFILL                                        B200 SXM    ·    BF16    ·    Batch 1", 22, "#9adbd6", 700, "start")
text(55, 117, "Qwen3.8-27B   推理全流程", 52, "white", 700, "start")
text(1540, 58, "首个 Token 理论前向耗时", 23, "#c7d9ee", 400, "end")
text(1540, 125, f"{total:.3f} ms", 61, "#89ead5", 700, "end")
text(60, 211, "01    输入与归一化", 26, ink, 700, "start")
text(1540, 211, "节点读法     单次耗时（μs） / 全模型累计（ms）", 23, gray, 700, "end")
rect(60, 237, 273, 83, ink)
text(196, 288, "8,192 个输入 Token", 23, "white", 700)
op(395, 237, 322, "Embedding", "embedding")
op(779, 237, 320, "Input RMSNorm", "input_norm")
rect(1161, 237, 379, 83, "#e1eaf3")
text(1350, 270, "进入第 1 层", 23, ink, 700)
text(1350, 300, "8,192 × 5,120", 21, gray)
for x in (333, 717, 1099):
    arrow(f"{x} 278 h58")
arrow("1350 320 v29 H40 V433 H73")
text(60, 385, "02    解码器主干    /    4 层为一组，按顺序执行 16 组", 26, ink, 700, "start")
text(1540, 385, "每一层都包含混合算子、残差归一化和 FFN", 21, gray, 400, "end")
for i in range(4):
    x = 78 + 315*i
    c = teal if i < 3 else blue
    rect(x, 404, 267, 59, c, 11)
    text(x+133, 442, f"第 {i+1} 层   "+("GDN" if i < 3 else "Gated GQA"), 22, "white", 700)
    arrow(f"{x+267} 433 h43")
rect(1338, 404, 202, 59, "#dee7f0", 11)
text(1439, 443, "× 16 组", 25, ink, 700)
text(800, 508, "每层按上方顺序选用下方一种路径，随后进入共同的残差和 FFN 步骤", 22, gray)
rect(60, 533, 870, 688, "#e0f3ef", 20)
rect(956, 533, 584, 688, "#e7ecfc", 20)
text(88, 579, "GDN    × 48 层", 28, teal, 700, "start")
text(900, 579, f"{gdn:.3f} ms", 27, teal, 700, "end")
text(984, 579, "Gated GQA    × 16 层", 27, blue, 700, "start")
text(1512, 579, f"{gqa:.3f} ms", 26, blue, 700, "end")
# Branches read the same normalized row. Z bypasses the delta recurrence.
arrow("495 593 V606", False)
arrow("240 606 H809", False)
for x in (240, 490, 647, 809):
    arrow(f"{x} 606 V628")
op(86, 632, 308, "QKV Projection", "gdn_qkv", teal)
op(418, 632, 144, "A Projection", "gdn_a", teal)
op(575, 632, 144, "B Projection", "gdn_b", teal)
op(732, 632, 154, "Z Projection", "gdn_z", teal)
op(86, 752, 308, "Causal Conv1D", "conv1d", teal)
op(418, 752, 301, "GDN Gate", "gdn_gate", teal)
for x in (240, 490, 647):
    arrow(f"{x} 715 V748")
op(86, 872, 308, "QK L2Norm", "qk_l2", teal)
arrow("240 835 V868")
arrow("240 955 V988")
arrow("371 835 V853 H405 V973 H350 V988")
text(424, 941, "V", 19, gray, 700)
arrow("569 835 V988")
text(584, 910, "β 与衰减系数", 19, gray, 400, "start")
op(86, 992, 633, "Chunk Gated Delta Rule   ·   C = 64", "delta_chunk", teal)
arrow("260 1075 V1108")
arrow("809 715 V1093 H440 V1108")
op(86, 1112, 406, "Gated RMSNorm", "gated_norm", teal)
arrow("492 1153 H542")
op(546, 1112, 340, "Output Projection", "gdn_out", teal)
for i, (name, key) in enumerate([
    ("QZKV Projection", "qz_kv"), ("QK RMSNorm + RoPE", "qk_norm_rope"),
    ("Causal Attention", "attention"), ("Sigmoid × Attention", "sigmoid_mul"),
    ("Output Projection", "out")]):
    y = 632 + 120*i
    op(988, y, 423, name, key, blue)
    if i:
        arrow(f"1200 {y-37} V{y-4}")
arrow("1411 673 H1494 V1033 H1415")
arrow("1411 793 H1440 V913 H1415")
text(1456, 858, "V", 19, blue, 700)
text(1510, 858, "Z", 19, blue, 700)
arrow("716 1195 V1245 H800 V1266")
arrow("1200 1195 V1245 H800", False)
rect(60, 1270, 1480, 76, "#dce7f1", 14)
text(800, 1318, f"残差相加 + RMSNorm（64 次）     ·     {data['add_norm'][0]:.3f} μs / 累计 {norm/2:.3f} ms", 24, ink, 700)
arrow("800 1346 V1377")
rect(60, 1381, 1480, 170, "#ffebda", 20)
text(88, 1425, "SwiGLU FFN    × 64 层", 27, orange, 700, "start")
text(1510, 1425, f"{ffn:.3f} ms    ·    占总耗时 {100*ffn/total:.2f}%", 25, orange, 700, "end")
op(88, 1445, 428, "GateUp Projection", "gate_up", orange)
op(585, 1445, 430, "SiLU × Up", "silu_mul", orange)
op(1084, 1445, 428, "Down Projection", "down", orange)
arrow("516 1486 H580")
arrow("1015 1486 H1080")
arrow("800 1551 V1578")
rect(60, 1582, 1480, 75, "#dce7f1")
text(800, 1628, f"残差相加 + RMSNorm（64 次）     ·     {data['add_norm'][0]:.3f} μs / 累计 {norm/2:.3f} ms", 24, ink, 700)
arrow("800 1657 V1718 H220 V1727")
text(60, 1704, "03    第 64 层后输出", 25, ink, 700, "start")
text(1540, 1704, "前 63 次进入下一层，最后一次包含最终 RMSNorm", 21, gray, 400, "end")
rect(60, 1731, 320, 83, "#e1eaf3")
text(220, 1781, "仅保留末位向量", 23, ink, 700)
op(445, 1731, 405, "LM Head   ·   248,320 词", "lm_head")
rect(915, 1731, 305, 83, "#e1eaf3")
text(1068, 1765, "选词 / 采样", 22, ink, 700)
text(1068, 1795, "未计时", 19, gray)
rect(1285, 1731, 255, 83, ink)
text(1412, 1781, "输出 1 个 Token", 22, "white", 700)
for x in (380, 850, 1220):
    arrow(f"{x} 1772 h60")
text(800, 1856, "理论 Roofline 估算   ·   分支按串行累计   ·   不含调度、启动和采样   ·   仅 Prefill，无额外 Decode", 21, gray)
assert seen == set(data)
add("</svg>")
(base.parents[1] / "docs" / "b200-flow.svg").write_text("\n".join(out), encoding="utf-8")
