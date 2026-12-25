# GDN Gate · 写入与衰减

## 计算过程

N 为 Token 数乘值头数。β=Sigmoid(b)，对数衰减为 −exp(A_log) × Softplus(a+dt_bias)。

```text
F = 2N, D = N(2w+8)
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。

预计算负指数系数并缓存头常量。另计 N 次 Sigmoid 和 N 次 Softplus。两路输入各 w 字节，两个结果按 FP32 交给 Delta Rule。

## Python 复算

```python
from ifsim import H100, gdn_gate

work = gdn_gate(1, 48)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
