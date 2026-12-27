# Top‑K · 路由筛选

R=rows 为 Token 数，C=cols 为候选数，每行返回 k 个值和索引。索引宽度 i=index_width，默认 4 字节。

## 推导

```text
D = R[Cw + k(w+i)]
```

扫描全部候选分数一次，再写出选中的值和索引。即使 k 很小，也要读取每行的 C 个候选。

访存时间为 D / hbm。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, topk

work = topk(128, 256, 8)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 1.2 可选参数

`algorithm="repeated_max"` 假设候选驻留片上，每次移除当前最大值。每行比较 K(2H−K−1)/2 次，H 为列数。默认 traffic 只计流量。

## 适用范围

仅给出流量下界。没有将比较次数当作 FLOPs，也没有估计排序、同步或临时空间。

## 源码与依据

独立扩展 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/dsv41.rs#L345) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
