# BMM · 批量矩阵乘法

batch 组独立的矩阵乘法，每组形状为 [m,k] × [k,n]。令 B 为组数。

## 推导

```text
F = 2Bmnk
D = Bw(mk + kn + mn)
```

每组都有自己的两块输入和一块输出，因此计算量、访存量都乘 B，算术强度保持不变。

计算时间为 F / tensor，访存时间为 D / hbm。取两者较大值。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, bmm

work = bmm(8, 32, 128, 64)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

若右矩阵在组间共享，按此公式会重复计入权重。这里将 MLA 专用 BMM 推广到任意形状。

## 源码与依据

推广 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/mla.rs#L528) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
