# Collective · 集合通信

N=ranks 为卡数，D=size 为逻辑消息字节数。计算单卡单向链路流量。

## 推导

```text
V = aD(N−1)/N
```

all_reduce 由归约分散和全收集两阶段组成，a=2。all_gather、reduce_scatter、all_to_all 均取 a=1。

AllGather 传完整输出大小，ReduceScatter 传完整输入大小，AllReduce 传单卡张量大小，AllToAll 传每卡分发前的总量（含本地份额）。

链路时间为 V / link。 

## Python 示例

```python
from ifsim import H100, collective

work = collective("all_reduce", 1048576, 8)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

假设均匀分片。单卡流量为零。未计启动延迟、链路争用或跨节点层次通信。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/communication.rs#L331) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
