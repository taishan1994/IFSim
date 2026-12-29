"""Generate layer timing and hierarchical dependency views for DeepSeek-V4.1."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
breakdown = json.loads((ROOT / "pro6000-operator-breakdown.json").read_text(encoding="utf-8"))

LAYERS = 40
ENGRAM_LAYERS = (1, 14)
PHASES = {
    "prefill": breakdown["ttft_input_c1"]["prefill_ms"],
    "decode": breakdown["tpot_output_c10"]["decode_ms"],
}

GLOBAL = {
    "embedding", "embedding_reduce.intra", "embedding_reduce.inter", "lm_head",
    "logits_gather", "cuda_submit", "pipeline.intra", "pipeline.inter",
}
COMM = {"attention_reduce.intra", "attention_reduce.inter", "ffn_reduce.intra", "ffn_reduce.inter"}

BIG_OPS = {
    "Residual + Norm": ["add_norm"],
    "MLA / DSA attention": [
        "q_down", "q_up", "kv_down", "index_query", "index_key", "index_weight",
        "index_score", "index_topk", "cache_store", "latent_read", "kv_up",
        "mla_prefill", "absorb_q", "mla_decode", "expand_v", "out",
    ],
    "MoE / FFN": [
        "router", "route_topk", "dispatch", "expert_permute", "expert_gate_up",
        "expert_silu_mul", "expert_down", "expert_unpermute", "combine",
        "weighted_sum", "gate_up", "silu_mul", "down", "shared_add",
    ],
    "TP communication": sorted(COMM),
    "Engram CPU→GPU": ["engram_prefetch", "engram"],
}

DEPENDENCIES = [
    ("norm", "attention"),
    ("attention", "attn_reduce"),
    ("attn_reduce", "ffn"),
    ("ffn", "ffn_reduce"),
    ("ffn_reduce", "engram_prefetch"),
    ("engram_prefetch", "engram"),
    ("engram", "output"),
]


def phase_total(ledger):
    return sum(float(value) for value in ledger.values())


def layer_times(ledger):
    total = phase_total(ledger)
    global_time = sum(float(ledger.get(name, 0.0)) for name in GLOBAL)
    engram_time = float(ledger.get("engram", 0.0) + ledger.get("engram_prefetch", 0.0))
    core = max(0.0, total - global_time - engram_time)
    base = core / LAYERS
    per_engram = engram_time / len(ENGRAM_LAYERS)
    rows = []
    for index in range(LAYERS):
        rows.append({
            "layer": index,
            "stage": 0,
            "base_ms": base,
            "engram_ms": per_engram if index in ENGRAM_LAYERS else 0.0,
            "communication_ms": sum(float(ledger.get(name, 0.0)) for name in COMM) / LAYERS,
            "total_ms": base + (per_engram if index in ENGRAM_LAYERS else 0.0),
            "engram": index in ENGRAM_LAYERS,
        })
    return rows


def dependency_graph():
    return {
        "big_operators": {
            name: {"small_operators": small, "parallel": name == "MLA / DSA attention"}
            for name, small in BIG_OPS.items()
        },
        "serial_edges": DEPENDENCIES,
        "parallel_groups": [
            {"name": "attention projections", "nodes": ["q_down", "kv_down", "index_query", "index_key", "index_weight"]},
            {"name": "expert compute", "nodes": ["expert_gate_up", "expert_silu_mul", "expert_down"]},
            {"name": "communication", "nodes": ["attention_reduce.intra", "ffn_reduce.intra"]},
        ],
        "notes": [
            "Within a phase, edges are critical-path dependencies. Operations in a parallel group share the same predecessor and are arbitrated by the resource model.",
            "Engram prefetch is a DMA dependency. Its uncovered tail is charged after overlap with the preceding layer.",
        ],
    }


def draw_dag(ax):
    nodes = {
        "norm": (0.06, 0.62, "Residual\n+RMSNorm", "#D9E6F2"),
        "attention": (0.23, 0.70, "MLA / DSA\nattention", "#BFD8EC"),
        "attn_reduce": (0.43, 0.70, "TP\nAttention\nReduce", "#F5E3A8"),
        "ffn": (0.60, 0.70, "MoE / FFN", "#C8E3C1"),
        "ffn_reduce": (0.78, 0.70, "TP\nFFN Reduce", "#F5E3A8"),
        "engram_prefetch": (0.50, 0.20, "Engram\nPrefetch", "#F2C6C6"),
        "engram": (0.70, 0.20, "Engram\nProjection", "#E7B0B0"),
        "output": (0.90, 0.20, "Residual\nOutput", "#D9E6F2"),
    }
    for src, dst in DEPENDENCIES:
        x1, y1, *_ = nodes[src]
        x2, y2, *_ = nodes[dst]
        ax.add_patch(FancyArrowPatch((x1 + .07, y1 + .07), (x2, y2 + .07), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=.8, color="#555555",
                                     connectionstyle="arc3,rad=0.0"))
    for _, (x, y, label, color) in nodes.items():
        ax.add_patch(FancyBboxPatch((x, y), .12, .14, boxstyle="round,pad=.015",
                                    facecolor=color, edgecolor="#555555", linewidth=.7))
        ax.text(x + .06, y + .07, label, ha="center", va="center", fontsize=7)
    ax.text(.03, .92, "Serial critical path", fontsize=8, weight="bold")
    ax.text(.23, .55, "parallelizable\nprojection group", fontsize=7, color="#555555")
    ax.axis("off")
    ax.set_title("Representative layer dependency DAG", fontsize=9.5, weight="bold", pad=8)


def main():
    payload = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "layers": LAYERS,
        "engram_layers": ENGRAM_LAYERS,
        "phases": {name: {"total_ms": phase_total(ledger), "layers": layer_times(ledger)}
                   for name, ledger in PHASES.items()},
        "dependency_graph": dependency_graph(),
        "accounting": "Layer totals are theoretical allocation of the phase ledger after removing embedding/head. Engram is assigned to layers 1 and 14. Communication is retained as a separate additive resource charge.",
    }
    (ROOT / "pro6000-layer-breakdown.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11.2, 6.8), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=.55, wspace=.32)
    ax = fig.add_subplot(gs[0, :])
    colors = {"base": "#396A93", "engram": "#C85A5A", "comm": "#E5B83F"}
    for row, phase, y in [(payload["phases"]["prefill"]["layers"], "Prefill C=1", .9),
                          (payload["phases"]["decode"]["layers"], "Decode C=11", .35)]:
        for item in row:
            ax.bar(item["layer"], item["base_ms"], width=.82, color=colors["base"], alpha=.88)
            if item["engram_ms"]:
                ax.bar(item["layer"], item["engram_ms"], bottom=item["base_ms"], width=.82, color=colors["engram"])
        ax.text(-1.2, max(x["total_ms"] for x in row) * .54, phase, ha="right", va="center", fontsize=8)
    ax.set_xlim(-2, LAYERS)
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("theoretical layer time (ms)")
    ax.set_title("Per-layer timing allocation · Engram layers highlighted", fontsize=9.5, weight="bold")
    ax.grid(axis="y", color="#D9D9D9", linewidth=.55)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors["base"], label="Layer compute"),
                       plt.Rectangle((0, 0), 1, 1, color=colors["engram"], label="Engram CPU→GPU + projection")],
              loc="upper right", frameon=False, ncol=2)
    draw_dag(fig.add_subplot(gs[1, 0]))
    ax3 = fig.add_subplot(gs[1, 1])
    comm_rows = [("Prefill C=1", PHASES["prefill"]), ("Decode C=11", PHASES["decode"])]
    names = [("Attention Reduce", "attention_reduce.intra"), ("FFN Reduce", "ffn_reduce.intra")]
    for y, (label, ledger) in enumerate(comm_rows):
        left = 0.0
        for color, (_, key) in zip(("#E5B83F", "#9E7399"), names):
            value = float(ledger.get(key, 0.0))
            ax3.barh(y, value, left=left, height=.42, color=color, edgecolor="white", linewidth=.3)
            left += value
        ax3.text(-.03, y, label, transform=ax3.get_yaxis_transform(), ha="right", va="center", fontsize=8)
    ax3.set_yticks([])
    ax3.set_xlabel("communication charge (ms)")
    ax3.set_title("Layer communication dependency", fontsize=9.5, weight="bold", pad=8)
    ax3.grid(axis="x", color="#D9D9D9", linewidth=.55)
    ax3.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#E5B83F", label="Attention Reduce"),
                        plt.Rectangle((0, 0), 1, 1, color="#9E7399", label="FFN Reduce")],
               loc="upper center", bbox_to_anchor=(.5, -.20), frameon=False, ncol=1)
    fig.suptitle("DeepSeek-V4.1-Flash-1017 · layer hierarchy and dependencies · TP4", fontsize=12, weight="bold")
    fig.savefig(ROOT / "pro6000-layer-dependencies.png", dpi=300, bbox_inches="tight", facecolor="white")
    doc_image = ROOT.parents[2] / "docs" / "assets" / "pro6000-layer-dependencies.png"
    doc_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(doc_image, dpi=300, bbox_inches="tight", facecolor="white")
    print(ROOT / "pro6000-layer-dependencies.png")


if __name__ == "__main__":
    main()
