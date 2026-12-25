# SigmoidAndMul · 输出门控

## 计算过程

对 Gated GQA 输出 O 计算 O × Sigmoid(z)，不再乘一次 z。

```text
F = N, D = 3Nw
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。

另有 N 次 Sigmoid。N 取本卡查询头数乘头维再乘 Token 数，不含 KV 头。

## Python 复算

```python
from ifsim import H100, sigmoid_and_mul

work = sigmoid_and_mul(6144)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
