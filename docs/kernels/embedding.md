# Embedding · 词向量查表

T=tokens 为查询数，H=hidden 为词向量维度。

## 推导

```text
D = THw
```

每个 Token 读取一行。词表大小影响常驻权重容量，但不会让每次查表扫描整个词表。

访存时间为 D / hbm。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, embedding

work = embedding(16, 4096)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 1.2 可选参数

默认只计权重读取。可选 `unique` 指定去重后的行数 U，`index_width` 和 `output_width` 指定 ID 与输出宽度。此时流量为 UHw + T(index_width + H × output_width)。

## 适用范围

默认遵循 AISim 的只读口径。可选参数不预测实际缓存命中率或随机访问效率。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/embedding.rs) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
