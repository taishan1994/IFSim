# Recurrent Delta Rule · 逐步递推

## 计算过程

每个值头维护 K×V 状态。衰减 KV，旧值读取 2KV−V，误差与门控 2V，外积累加 2KV，输出读取 2KV−V。

```text
F = 7BHKV, state = BHKVw_s
D = B[2(GK+HV)w+8H]+2state
```

F 为基础浮点操作数，D 为字节流量，w 为激活元素字节数。w_s 为状态元素字节数。

B 为批量，H 是值头数，G 是共享的 Q/K 头数，默认 G=H。每头一次 exp，输入门为 FP32。默认状态每元素 4 字节，单请求示例 3 MiB。

## Python 复算

```python
from ifsim import H100, recurrent_gated_delta_rule

work = recurrent_gated_delta_rule(1, 48, 128, 128, key_heads=16)
print(work.special, work.state_bytes, work.on(H100).us)
```

<!-- estimate -->

特殊函数与比较独立计数，未换算为延迟。参见[混合模型中的调用位置与假设](../hybrid.md)。

## 实现

<!-- source -->
