# Elementwise · 逐元素操作

N 为 elements，I 和 O 为等长输入和输出张量的数量。默认每元素 2 字节。

## 推导

```text
D = N(I+O)w
```

残差加法读取两份向量并写回一份。4096 个 BF16 元素共搬运 24576 字节。

访存时间为 D / hbm。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, elementwise

work = elementwise(4096, inputs=2)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 1.2 可选参数

传入 `ops=1` 可为每个元素计一次标量运算。默认 0，保留只读写的估算。

## 适用范围

默认只估带宽时间。广播、特殊函数吞吐及融合后省去的中间张量需要单独处理。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/elementwise.rs) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
