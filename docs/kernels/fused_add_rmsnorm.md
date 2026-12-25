# Fused Add RMSNorm · 残差融合

## 计算过程

先求 r=x+u，再对 r 做 RMSNorm。读两行，默认写 r 和归一化输出两行。

```text
F = R(5H+1), D = (3+keep_residual)RHw
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。R 为行数，H 为行宽。

每行另计一次 rsqrt。保留残差时比独立 Add 与 Norm 少读一次 r。末端不再使用 r 时可设 keep_residual=False。

## Python 复算

```python
from ifsim import H100, fused_add_rmsnorm

work = fused_add_rmsnorm(1, 5120)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
