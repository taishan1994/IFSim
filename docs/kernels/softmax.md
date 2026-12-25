# Softmax · 稳定归一化

## 计算过程

按行减去最大值，计算指数并求和，乘以分母的倒数。减法、求和、乘法分别为 H、H−1、H。

```text
F = R(3H−1), D = 2RHw
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。R 为行数，H 为行宽。

另计 R(H−1) 次比较、RH 次 exp、R 次倒数。行内中间结果假设驻留片上。未自动叠加到融合 Attention。

## Python 复算

```python
from ifsim import H100, softmax

work = softmax(1, 248320)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
