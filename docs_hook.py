"""Render examples from a restricted literal call, never execute Markdown."""
import ast
import inspect
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from ifsim import H100, kernels


def on_page_markdown(markdown, page, **kwargs):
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
