# L2Norm · 向量归一化

## 计算过程

对一行做平方、求和、加 ε，再乘逆平方根。与 RMSNorm 相比没有均值系数和通道缩放。

```text
F = 3RH, D = 2RHw
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。R 为行数，H 为行宽。

每行另计一次 rsqrt。GDN 的 Q 和 K 各 16 个头，重复到 48 个值头之前合计 32 行。

## Python 复算

```python
from ifsim import H100, l2norm

work = l2norm(32, 128)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
