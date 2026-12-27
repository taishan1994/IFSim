# Reduction · 行求和

将 R=rows 行、C=cols 列的矩阵按行求和，得到 R 个同精度输出。

## 推导

```text
F = R(C−1)
D = R(C+1)w
```

每行 C 个数求和需 C−1 次加法。读取 RC 个数、写回 R 个结果。加法使用 scalar 峰值。

计算时间为 F / scalar，访存时间为 D / hbm。取两者较大值。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, reduction

work = reduction(32, 4096)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 1.2 可选参数

`kind="sum_squares"` 在求和前增加每元素一次乘法。`kind="max"` 则将每行 H−1 次比较记录到 special。

## 适用范围

假设部分和留在片上。此模型只覆盖求和，完整 Softmax 还需要最大值、指数与归一化。

## 源码与依据

独立扩展 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/elementwise.rs) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
