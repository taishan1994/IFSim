# Attention · 预填充与解码

[FlashAttention、PagedAttention 与 Split-KV 理论分析](../attention-backends.md)涵盖分块、页表、分区归约和 B200 整模型对比。

B=batch，S=seq，H=heads，G=kv_heads，d=dim，v=kv_width。H 必须能被 G 整除。P 为每头每序列的查询与键配对数，Q 为查询数，L 为计入流量的 KV 行数。

## 推导

```text
F = 4BHdP
D = Bd(4HQ + 2GLv)
```

QK 和 PV 各需 2d 次浮点操作。Q 与输出均为 BF16，K 和 V 使用 v 字节。

| phase | Q | L | P |
|---|---:|---:|---:|
| prefill | S | S | U(U+1)/2 + (S−U)U |
| decode | 1 | U−1 | U |

U=min(S, window)，无窗口时 U=S。窗口包含当前位置。Decode 当前 K/V 假设仍在片上，参与计算但不计历史读取。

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

## 1.2 可选参数

Prefill 可设 `prefix=P`。令 f(n) 为上表的因果配对数，新增 S 行的配对数是 f(P+S)−f(P)。历史读取行数为 P，窗口模式最多读取 window−1 行历史。该参数与规划器的共享页参数分开使用。

## 适用范围

1.1 对普通注意力逐行统计因果配对数，替代早期的三角和窗口近似。无前缀计算复用。未单计 Softmax、RoPE、投影或 Decode 新 KV 写入。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/perf_database/attention.rs#L1121) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
