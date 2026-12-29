from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "pro6000-operator-breakdown.json").read_text(encoding="utf-8"))
SEARCH = json.loads((ROOT / "pro6000-deepseek-v41-search.json").read_text(encoding="utf-8"))
OUT = ROOT / "pro6000-e2e-breakdown.png"
DOC_OUT = ROOT.parents[2] / "docs" / "assets" / "pro6000-e2e-breakdown.png"
DOC_OUT.parent.mkdir(parents=True, exist_ok=True)

# Compact paper figure settings inspired by NeurIPS figures.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "figure.facecolor": "white",
})

blue = "#396A93"
green = "#4E9F73"
orange = "#D9822B"
red = "#C85A5A"
comm_colors = ["#6FAEAA", "#E5B83F", "#9E7399"]
operator_colors = ["#396A93", "#5D8FB8", "#6EAA7A", "#D9822B", "#C85A5A", "#8064A2", "#9B9B9B", "#C5C5C5", "#B8A05A"]

fig = plt.figure(figsize=(11.2, 7.2), dpi=220)
grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.32], width_ratios=[1.18, 1.0], hspace=0.52, wspace=0.30)
ax_timeline = fig.add_subplot(grid[0, :])
ax_ops = fig.add_subplot(grid[1, 0])
ax_comm = fig.add_subplot(grid[1, 1])

# ---------- request-level timeline ----------
a0 = SEARCH["ttft_input_search"]["winner"]
a1 = SEARCH["tpot_output_search"]["winner"]
first = float(a0["ttft_ms"])
for i in range(5):
    start = first * i
    ax_timeline.barh(1.15 + i * 0.13, first, left=start, height=0.075, color=blue, edgecolor="none")
ax_timeline.text(0, 1.78, "TTFT constraint · C=1 · first 5 of 10 requests", fontsize=8.5, weight="bold", va="center")

prefill = float(a1["ttft_ms"])
decode = float(a1["tpot_ms"]) * 1023
ax_timeline.barh(0.30, prefill, height=0.12, color=green, edgecolor="none")
ax_timeline.barh(0.30, decode, left=prefill, height=0.12, color=orange, edgecolor="none")
draft = float(a1.get("draft_ms", 0))
ax_timeline.barh(0.30, draft, left=prefill + decode * 0.34, height=0.045, color=red, edgecolor="none")
ax_timeline.text(0, 0.58, "TPOT constraint · C=11 · 110 requests", fontsize=8.5, weight="bold", va="center")
ax_timeline.annotate("1.236 s", (first / 2, 0.94), ha="center", va="bottom", fontsize=7.5)
ax_timeline.annotate("2.273 s", (prefill / 2, 0.39), ha="center", va="bottom", fontsize=7.5)
ax_timeline.annotate("29.10 s decode tail", (prefill + decode / 2, 0.39), ha="center", va="bottom", fontsize=7.5)
ax_timeline.set_yticks([0.30, 1.15 + 0.13 * 2])
ax_timeline.set_yticklabels(["TPOT C=10", "TTFT C=1"])
ax_timeline.set_xlabel("Replay time (ms)")
ax_timeline.grid(axis="x", color="#D9D9D9", linewidth=0.55)
ax_timeline.set_axisbelow(True)
ax_timeline.legend(handles=[
    Patch(facecolor=green, label="Prefill / first token"),
    Patch(facecolor=orange, label="Decode tail"),
    Patch(facecolor=red, label="DSpark draft + verify"),
], ncol=3, loc="upper right", frameon=False, bbox_to_anchor=(1, 1.02))

# ---------- operator ledger ----------
rows = [
    ("TTFT C=1\nPrefill", DATA["ttft_input_c1"]["prefill_ms"]),
    ("TPOT C=10\nPrefill", DATA["tpot_output_c10"]["prefill_ms"]),
    ("TPOT C=10\nDecode", DATA["tpot_output_c10"]["decode_ms"]),
]
for y, (label, ledger) in enumerate(rows):
    ordered = sorted(ledger.items(), key=lambda item: item[1], reverse=True)
    top = ordered[:7]
    other = sum(value for _, value in ordered[7:])
    values = top + [("Other", other)]
    left = 0.0
    for i, (name, value) in enumerate(values):
        ax_ops.barh(y, value, left=left, height=0.53, color=operator_colors[i], edgecolor="white", linewidth=0.3)
        left += value
    ax_ops.text(-0.02, y, label, transform=ax_ops.get_yaxis_transform(), ha="right", va="center", fontsize=8)
ax_ops.set_yticks([])
ax_ops.set_xlabel("Cumulative Kernel Ledger time (ms)")
ax_ops.set_title("Operator ledger", pad=8)
ax_ops.grid(axis="x", color="#D9D9D9", linewidth=0.55)
ax_ops.set_axisbelow(True)
legend_names = ["MLA / Attention", "TP reduce", "FFN reduce", "Expert Gate-Up", "Expert Down", "Projection", "Norm / routing", "Other"]
ax_ops.legend(handles=[Patch(facecolor=operator_colors[i], label=name) for i, name in enumerate(legend_names)],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, handlelength=1.1, columnspacing=1.2)

# ---------- communication ledger ----------
comm = [
    ("TTFT C=1", DATA["ttft_input_c1"]["derived"]["prefill_ms"]["communication_ledger"]),
    ("TPOT C=10\nPrefill", DATA["tpot_output_c10"]["derived"]["prefill_ms"]["communication_ledger"]),
    ("TPOT C=10\nDecode", DATA["tpot_output_c10"]["derived"]["decode_ms"]["communication_ledger"]),
]
comm_names = [("Embedding Reduce", "embedding_reduce.intra"), ("Attention Reduce", "attention_reduce.intra"), ("FFN Reduce", "ffn_reduce.intra")]
for y, (label, ledger) in enumerate(comm):
    left = 0.0
    for i, (_, key) in enumerate(comm_names):
        value = float(ledger.get(key, 0.0))
        ax_comm.barh(y, value, left=left, height=0.53, color=comm_colors[i], edgecolor="white", linewidth=0.3)
        left += value
    ax_comm.text(-0.02, y, label, transform=ax_comm.get_yaxis_transform(), ha="right", va="center", fontsize=8)
ax_comm.set_yticks([])
ax_comm.set_xlabel("TP4 intra-node charge (ms)")
ax_comm.set_title("Communication ledger · 50 GB/s P2P", pad=8)
ax_comm.grid(axis="x", color="#D9D9D9", linewidth=0.55)
ax_comm.set_axisbelow(True)
ax_comm.legend(handles=[Patch(facecolor=c, label=n) for c, (n, _) in zip(comm_colors, comm_names)],
               loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False, handlelength=1.1)

fig.suptitle("DeepSeek-V4.1-Flash-1017 · RTX PRO 6000 · TP4", fontsize=12, weight="bold", y=0.985)
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(DOC_OUT, dpi=300, bbox_inches="tight", facecolor="white")
print(OUT)
