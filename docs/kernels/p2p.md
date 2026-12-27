# P2P · 点对点传输

size 为一次单向传输的载荷字节数。

## 推导

```text
V = size
```

发送端向接收端传输一份激活。用单向链路带宽除算，示例传输 8 MiB。

链路时间为 V / link。 

## Python 示例

```python
from ifsim import H100, p2p

work = p2p(8388608)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

不叠加两端 HBM 读写、启动延迟和排队。跨节点时请将 link 改成相应的单卡单向带宽。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/communication.rs#L486) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
