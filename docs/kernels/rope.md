# RoPE · 部分旋转

## 计算过程

T 个位置，每个位置 A 个 Q/K 头，完整维 Dₕ，旋转前 d 维。每对旋转需要四乘两加。

```text
F = 3TAd, D = Tw(2Ad+d)
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。

默认按原地更新和每个位置一次角度表读取。copy_tail=True 时将 2Ad 换为 2ADₕ，table=False 时去掉最后的 d。多模态预排频率可复用此式，索引生成另计。

## Python 复算

```python
from ifsim import H100, rope

work = rope(1, 28, 256, 64)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
