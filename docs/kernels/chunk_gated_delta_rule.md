# Chunk Delta Rule · 分块预填充

此算子的 chunk 是 GDN 内部块长。要把提示分多轮经过全部层，请使用[模型级分块](../chunked.md)。

## 计算过程

B 条序列、长度 S、H 个值头、G 个 Q/K 头。补齐到 C 的倍数。每块计算两次 K 维方阵积及一次块内值聚合。两个单位下三角求解共有 K+V 列右端项，每列 C(C−1) 次运算。旧状态预测、跨块读出和状态更新再做三次矩阵乘法。

```text
blocks = BH ceil(S/C)
F = blocks [4C²K + 2C²V + C(C−1)(K+V) + 6CKV]
D = BS[2(GK+HV)w+8H] + (1+initial)BHKVw_s
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。w_s 为状态元素字节数。

默认从零状态开始，initial=True 增加一次状态读取。流量只含融合边界，未计块内临时读写、逐元素衰减和指数。时间采用 BF16 矩阵峰值作为乐观下界，实际求解不保证达到此峰值。

## Python 复算

```python
from ifsim import H100, chunk_gated_delta_rule

work = chunk_gated_delta_rule(1, 128, 48, 128, 128, chunk=64, key_heads=16)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
