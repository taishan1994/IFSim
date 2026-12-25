# Activation · 激活函数

## 计算过程

输入和输出各 N 个元素。SiLU(x)=x × Sigmoid(x)，每个元素增加一次乘法。

```text
D = 2Nw, F_silu = N
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。

kind 支持 silu、sigmoid、gelu、softplus。后三者按 N 次函数调用单列，不假定具体多项式近似。

## Python 复算

```python
from ifsim import H100, activation

work = activation(6144, kind="silu")
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
