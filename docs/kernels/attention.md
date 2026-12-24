# Attention · 预填充与解码

B=batch，S=seq，H=heads，G=kv_heads，d=dim，v=kv_width。H 必须能被 G 整除。P 为每头每序列的查询与键配对数，Q 为查询数，L 为计入流量的 KV 行数。

## 推导

```text
F = 4BHdP
D = Bd(4HQ + 2GLv)
```

QK 和 PV 各需 2d 次浮点操作。Q 与输出均为 BF16，K 和 V 使用 v 字节。

| phase | Q | L | P |
|---|---:|---:|---:|
| prefill | S | S | S²/2，若 S > window 则为 S×window |
| decode | 1 | min(S−1, window) | L |

省略 window 时不截断。示例中 seq 包含当前 Token，实际读取 4096 个历史位置。把 G 从 8 改为 32，可观察 GQA 与 MHA 的 KV 流量差别。

计算时间为 F / tensor，访存时间为 D / hbm。取两者较大值。 

## Python 示例

```python
from ifsim import H100, attention

work = attention(4, 4097, 32, 8, 128, phase="decode")
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

沿用 AISim 的因果三角近似和窗口近似。无前缀复用。未单计 Softmax、RoPE、投影或 Decode 新 KV 写入。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/perf_database/attention.rs#L1121) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/kernels.py)

<!-- source -->
