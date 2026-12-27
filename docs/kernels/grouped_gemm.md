# Grouped GEMM · 专家矩阵乘法

rows 给出当前卡每个专家收到的行数。每个活跃专家有独立的 k×n 权重。令 R 为行数之和，A 为非空专家数。

## 推导

```text
F = 2Rnk
D = w[R(k+n) + Akn]
```

每条路由读取 k 个元素并写 n 个元素。例中 16 行分给 3 个活跃专家。改为 [16,0,0,0] 后 FLOPs 不变，但只读一份权重。

计算时间为 F / tensor，访存时间为 D / hbm。取两者较大值。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, grouped_gemm

work = grouped_gemm([8, 0, 4, 4], 4096, 1024)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

只计一次投影。完整 SwiGLU 需要 Gate、Up、Down，并另计激活和通信。已分片的 rows 不再除以 EP。

## 源码与依据

推广 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/moe.rs#L1018) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
