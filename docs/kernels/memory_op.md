# MemoryOp · 数据搬运

read、write 直接传字节数。

## 推导

```text
D = read + write
```

复制 1 MiB 需要读取和写入各 1 MiB，合计 2 MiB 的 HBM 流量。

访存时间为 D / hbm。 w 表示 width，每个元素的字节数。

## Python 示例

```python
from ifsim import H100, memory_op

work = memory_op(1048576, 1048576)
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

仅描述本卡显存。跨卡传输使用 P2P。若其他融合算子已计入读写，请勿重复累加。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/attention.rs#L52) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
