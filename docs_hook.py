"""Render examples from a restricted literal call, never execute Markdown."""
import ast
import csv
import inspect
import json
import re
import sys
from pathlib import Path
from latex2mathml.converter import convert

sys.path.insert(0, str(Path(__file__).parent / "src"))
from ifsim import DEVICES, H100, Model, Plan, analyze, kernels, predict, search


def ranking(example, cards, **options):
    model = Model.from_hf(Path(__file__).parent / "examples" / example)
    rows = search(model, cards, **options)
    if not rows:
        raise ValueError(f"No feasible plans for {example}")
    lines = ["| TP/PP/DP/EP | 本地批量 | 全局请求 | 峰值 GiB | TTFT ms | TPOT ms | 输出 tok/s |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows[:5]:
        p = r.plan
        lines.append(f"| {p.tp}/{p.pp}/{p.dp}/{p.ep} | {p.batch} | {p.requests} | "
                     f"{r.peak.total/2**30:.2f} | {r.ttft_ms:.2f} | "
                     f"{r.tpot_ms:.3f} | {r.output_tps:.1f} |")
    return "\n".join(lines)


def slo_data(markdown):
    """Embed numeric snapshots only. Never run a full capacity sweep at site build."""
    from math import isclose, isfinite

    root = Path(__file__).parent / "docs/data/b200-slo.csv"
    data = {"bf16": [], "nvfp4": []}
    with root.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            q = row["quant"]
            n = int(row["concurrency"])
            ttft, tpot, inputs, outputs, peak = (
                float(row[key])
                for key in ("ttft_ms", "tpot_ms", "input_tps", "output_tps", "peak_gib")
            )
            valid = (
                n == len(data[q]) + 1
                and int(row["requests"]) == 10 * n
                and all(
                    isfinite(x) and x > 0 for x in (ttft, tpot, inputs, outputs, peak)
                )
                and row["status"] in ("accepted", "rejected")
                and (ttft <= 2000 and tpot <= 30) == (row["status"] == "accepted")
                and isclose(inputs, 8 * outputs, abs_tol=1e-6)
            )
            if not valid:
                raise ValueError("invalid theoretical grid row " + str(row))
            data[q].append(
                dict(c=n, ttft=ttft, tpot=tpot, input=inputs, output=outputs, peak=peak)
            )
    for fmt, points in data.items():
        if len(points) != 32:
            raise ValueError("expected 32 concurrency levels per format")
        c = max(p["c"] for p in points if p["ttft"] <= 2000 and p["tpot"] <= 30)
        if f"{fmt.upper()} 最多通过 {c} " not in markdown:
            raise ValueError("update the SLO page summary for " + fmt)
        for p in points[c - 1 : c + 1]:
            text = (
                f"|{fmt.upper()}|{p['c']}|{10 * p['c']}|{p['ttft']:.3f}|"
                f"{p['tpot']:.3f}|{p['input']:.2f}|{p['output']:.2f}|"
            )
            if text not in markdown:
                raise ValueError("update the SLO boundary table: " + text)
    return json.dumps(data,separators=(",",":"),allow_nan=False)


def on_page_markdown(markdown, page, **kwargs):
    if page.file.src_uri == "b200-slo.md":
        return markdown.replace("SLO_DATA",slo_data(markdown))
    if page.file.src_uri == "integrated.md":
        # Leave code literals intact when translating inline equations.
        return re.sub(r"```[\s\S]*?```|`[^`\n]*`|\$([^$\n]+)\$",
                      lambda m: convert(m.group(1), display="inline") if m.group(1) else m.group(0), markdown)
    if page.file.src_uri == "continuous.md":
        root = Path(__file__).parent / "examples/qwen3.8-27b"
        trace = json.loads((root / "arrivals.json").read_text(encoding="utf-8"))
        result = predict(Model.from_hf(root), Plan(batch=2), device=DEVICES["b200"],
                         requests=trace, prefill_chunk_size=512, max_num_batched_tokens=768,
                         block=16, scheduling_policy="priority")
        table = ["| 开始 ms | 耗时 ms | 请求与输入行数 | 等待 | 抢占 | 完成 | KV 页 |",
                 "|---:|---:|---|---|---|---|---:|"]
        for row in result.timeline:
            lanes = " + ".join(f"{x['id']} × {x['query']}" for x in row["lanes"])
            events = " | ".join(", ".join(row[k]) or "—" for k in ("waiting", "preempted", "finished"))
            table.append(f"| {row['start_ms']:.2f} | {row['ms']:.2f} | {lanes} | {events} | {row['pages']} |")
        markdown = markdown.replace("<!-- continuous-table -->", "\n".join(table))
    if page.file.src_uri == "chunked.md":
        model = Model.from_hf(Path(__file__).parent / "examples/qwen3.8-27b")
        table = ["| 每请求分块 | 轮数 | 纯 Prefill TTFT ms | 纯 Prefill 工作区 MiB | 混跑 TTFT ms | 已有请求平均间隔 ms | 最长间隔 ms |",
                 "|---:|---:|---:|---:|---:|---:|---:|"]
        for size in (8192, 4096, 2048, 1024, 512, 256, 128):
            opts = dict(device=DEVICES["b200"], prompt=8192, output=1024, prefill_chunk_size=size)
            solo = predict(model, **opts)
            mixed = predict(model, decode_batch=8, decode_history=8192, **opts)
            table.append(f"| {size} | {len(solo.chunk_report)} | {solo.ttft_ms:.3f} | "
                         f"{solo.peak.activation/2**20:.2f} | {mixed.ttft_ms:.3f} | "
                         f"{mixed.mixed_tpot_ms:.3f} | {mixed.mixed_max_ms:.3f} |")
        return markdown.replace("<!-- chunk-table -->", "\n".join(table))
    if page.file.src_uri == "precision.md":
        from dataclasses import replace
        from ifsim import PRESETS
        model = Model.from_hf(Path(__file__).parent / "examples/qwen3.8-27b")
        table = ["| --quant | 常驻权重 GiB | 融合 TTFT ms | 融合 TPOT ms | 独立 TPOT ms |",
                 "|---|---:|---:|---:|---:|"]
        opts = dict(device=DEVICES["b200"], prompt=8192, output=1024)
        for name in ("bf16", "fp8", "int8", "int4", "nvfp4", "nvfp4_w4a16", "int8_w8a8"):
            fused = predict(model, quant=name, **opts)
            separate = predict(model, quant=replace(PRESETS[name], mode="separate"), **opts)
            table.append(f"| {name} | {fused.peak.weights/2**30:.3f} | {fused.ttft_ms:.3f} | "
                         f"{fused.tpot_ms:.6f} | {separate.tpot_ms:.6f} |")
        return markdown.replace("<!-- precision-table -->", "\n".join(table))
    if page.file.src_uri == "hybrid.md":
        path = Path(__file__).parent / "examples/qwen3.8-27b/b200-8192-1.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))[1:]
        table = ["| 模块 | 算子 | 次数 | 计算 μs | 访存 μs | 单次 μs | 合计 ms | 占比 | 瓶颈 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for group, op, count, _, _, comp, mem, us, ms, share, bound in rows:
            table.append(f"| {group} | {op} | {count} | {float(comp):.3f} | {float(mem):.3f} | "
                         f"{float(us):.3f} | {float(ms):.4f} | {float(share):.2f}% | {bound} |")
        return markdown.replace("<!-- b200-report -->", "\n".join(table))
    if page.file.src_uri == "analysis.md":
        model = Model.from_hf(Path(__file__).parent / "examples/qwen3-8b")
        report = analyze(model, Plan(tp=2, batch=4), block=16, prefix=128,
                         exact_decode=True, overlap_fraction=0.5)
        example = f"""| Qwen3‑8B 示例 | 当前源码计算值 |
| --- | ---: |
| 图内逻辑参数 | {report['parameters']['total']:,} |
| 单 Token 激活参数 | {report['parameters']['active_per_token']:,} |
| 峰值显存 | {report['peak_gib']:.3f} GiB |
| QKV 临界行数 | {report['critical_projection_rows']:.2f} |
| KV 临界历史长度 | {report['kv_crossover_history']:,.0f} |
| 基准 TTFT | {report['prediction']['ttft_ms']:.3f} ms |
| 假设重叠 50% 的 Prefill | {report['prefill_scenario_ms']['partial']:.3f} ms |"""
        return markdown.replace("<!-- analysis-example -->", example)
    if page.file.src_uri in ("mpc.md", "role-pool.md", "open-pd.md", "traffic.md", "agent-mc.md", "agent-dag.md", "cache-fabric.md", "prefix-cache.md", "pd-resources.md", "pd.md", "kv-reshard.md", "sharded-kv.md", "context-parallel.md", "sm-residency.md", "cuda-streams.md", "concurrent-migration.md", "dp-migration.md", "kv-migration.md", "ep-continuous.md", "moe-pipeline.md", "dsa-costs.md", "window-fusion.md", "latent.md", "attention-backends.md", "execution.md", "dual-slo.md", "dynamic.md", "continuous.md", "unified.md", "resources.md", "distributed.md", "scenarios.md"):
        def equation(match):
            math = convert(match.group(1).strip(), display="block")
            return f'<div class="equation">{math}</div>'
        return re.sub(r"(?ms)^\$\$\n(.*?)\n\$\$$", equation, markdown)
    if page.file.src_uri == "search.md":
        qwen = dict(example="qwen3-8b", cards=4, batches=[1, 4, 16], prompt=2048, output=256)
        deep = ranking("deepseek-v32", 8, batches=[1, 4], dtype="int4", prompt=4096, output=128)
        return (markdown.replace("<!-- qwen -->", ranking(**qwen))
                .replace("<!-- latency -->", ranking(**qwen, objective="latency"))
                .replace("<!-- deepseek -->", deep))
    if not page.file.src_uri.startswith("kernels/"):
        return markdown
    name = Path(page.file.src_uri).stem
    fn = getattr(kernels, name)
    expr = re.search(r"^work = (.+)$", markdown, re.M).group(1)
    call = ast.parse(expr, mode="eval").body
    if call.func.id != name:
        raise ValueError(expr)
    work = fn(*(ast.literal_eval(x) for x in call.args),
              **{kw.arg: ast.literal_eval(kw.value) for kw in call.keywords})
    r = work.on(H100)
    table = f"""**H100 SXM · 单卡结果**

| 指标 | 值 |
| --- | ---: |
| FLOPs（计入模型） | {r.flops:,} |
| HBM 字节 | {r.hbm_bytes:,} |
| 状态容量（字节） | {work.state_bytes:,} |
| 特殊函数与比较 | {", ".join(f"{k} × {v:,}" for k, v in work.special) or "—"} |
| 链路字节 | {r.link_bytes:,.2f} |
| 计算时间 | {r.compute_s*1e6:.6f} μs |
| 访存时间 | {r.memory_s*1e6:.6f} μs |
| 通信时间 | {r.link_s*1e6:.6f} μs |
| **理论耗时** | **{r.us:.6f} μs** |
| 主导因素 | {r.bottleneck} |

零表示该项没有计入模型或工作量为零。"""
    source = "```python\n" + inspect.getsource(fn) + "\n```"
    return markdown.replace("<!-- estimate -->", table).replace("<!-- source -->", source)
