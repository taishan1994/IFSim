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

## 适用范围

遵循 AISim 的只读口径。输出写回、重复命中和随机访问效率未计入。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/embedding.rs) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/kernels.py)

<!-- source -->
