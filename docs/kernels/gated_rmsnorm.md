# Gated RMSNorm · 门控归一化

## 计算过程

逐头计算 RMSNorm(x) × SiLU(z)。每个元素增加 z 乘 Sigmoid(z) 以及与归一化向量相乘两次运算。

```text
F = R(6H+1), D = 3RHw
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。R 为行数，H 为行宽。

额外统计 R 次 rsqrt 和 RH 次 Sigmoid。GDN 的 48 个头共享长度 128 的缩放参数。

## Python 复算

```python
from ifsim import H100, gated_rmsnorm

work = gated_rmsnorm(48, 128)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
