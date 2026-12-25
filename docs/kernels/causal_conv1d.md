# Causal Conv1D · 因果逐通道卷积

## 计算过程

B 条序列、S 个新位置、C 通道、K 个卷积系数。N=BSC。卷积后默认融合 SiLU。L 是缓存槽数。

```text
F = 2NK + N, state = BCLw, D = (2N+CK)w + (1+decode)state
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。

冷 Prefill 仅写末状态。Decode 读写整个缓冲。K=4 时默认四槽占 80 KiB，可指定 slots=3。silu=False 去掉 N 次乘法和 N 次 Sigmoid。

## Python 复算

```python
from ifsim import H100, causal_conv1d

work = causal_conv1d(1, 1, 10240, 4, decode=True)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
