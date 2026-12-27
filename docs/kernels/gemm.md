# GEMM · 矩阵乘法

输入 A 为 m×k，权重 B 为 k×n，输出 C 为 m×n。每个输出做 k 次乘加，按一次乘法加一次加法计。

## 推导

```text
F = 2mnk
D = w(mk + kn + mn)
```

分别读取 A、B 一次，再写 C 一次。m 较小时，权重 kn 主导流量。把 m 从 1 调到 512，观察 H100 上瓶颈如何变化。

计算时间为 F / tensor，访存时间为 D / hbm。取两者较大值。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, gemm

work = gemm(1, 4096, 4096)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

不计 bias、缓存复用或分块重读。输入、权重和输出共用 width。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/perf_database/gemm.rs#L532) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
