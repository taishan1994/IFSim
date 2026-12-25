# RMSNorm · 均方根归一化

## 计算过程

每行平方 H 次，累加 H−1 次，再乘均值系数、加 ε。归一化与缩放各 H 次乘法。

```text
F = R(4H+1), D = 2RHw
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。R 为行数，H 为行宽。

每行另计一次 rsqrt。预先把 Qwen 的偏移权重合成 1+γ，缩放向量驻留缓存。示例每行读写 20 KiB。

## Python 复算

```python
from ifsim import H100, rmsnorm

work = rmsnorm(1, 5120)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
