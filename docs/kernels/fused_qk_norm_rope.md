# Fused QK Norm RoPE · 归一化与旋转

## 计算过程

T 个位置，A 个头。先在完整 H 维归一化，再旋转 d 维，省去归一化中间结果的落地。

```text
F = TA(4H+1+3d), D = Tw(2AH+d)
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。

额外 TA 次 rsqrt。示例取 24 个 Q 头和 4 个 K 头。d=64，未旋转的 192 维也必须归一化。

## Python 复算

```python
from ifsim import H100, fused_qk_norm_rope

work = fused_qk_norm_rope(1, 28, 256, 64)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
