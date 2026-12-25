# SiLUAndMul · FFN 门控

## 计算过程

逐元素计算 g × Sigmoid(g) × u。两个输入各读一次，最终写一个输出。

```text
F = 2N, D = 3Nw
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。

另有 N 次 Sigmoid。独立执行 SiLU 和乘法需要 5Nw，BF16 每行融合节省 68 KiB。

## Python 复算

```python
from ifsim import H100, silu_and_mul

work = silu_and_mul(17408)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
