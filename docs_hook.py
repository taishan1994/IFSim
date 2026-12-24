"""Render examples from a restricted literal call, never execute Markdown."""
import ast
import inspect
import re
import sys
from pathlib import Path
from latex2mathml.converter import convert

sys.path.insert(0, str(Path(__file__).parent / "src"))
from ifsim import H100, Model, Plan, analyze, kernels, search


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


def on_page_markdown(markdown, page, **kwargs):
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
    if page.file.src_uri in ("unified.md", "resources.md", "distributed.md", "scenarios.md"):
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
| 链路字节 | {r.link_bytes:,.2f} |
| 计算时间 | {r.compute_s*1e6:.6f} μs |
| 访存时间 | {r.memory_s*1e6:.6f} μs |
| 通信时间 | {r.link_s*1e6:.6f} μs |
| **理论耗时** | **{r.us:.6f} μs** |
| 主导因素 | {r.bottleneck} |

零表示该项没有计入模型或工作量为零。"""
    source = "```python\n" + inspect.getsource(fn) + "\n```"
    return markdown.replace("<!-- estimate -->", table).replace("<!-- source -->", source)
