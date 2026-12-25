# TP、PP、DP、EP 与上下文并行

[上下文并行](context-parallel.md)让多卡合作处理同一请求。先确定每个注意力副本的批量，再计算全局并发。

```text
总卡数 = TP × PP × DP × EP × CP × PCP
全局请求数 = batch × DP × EP
```

| 维度 | 切分对象 | 时间与显存影响 |
| --- | --- | --- |
| TP | 头数、FFN 中间维、词表 | 本地权重缩小，每层 Attention 与 FFN 输出各一次 AllReduce |
| PP | 按顺序分配层，余数从首段开始分 | 首尾各承担词表权重，阶段之间传输激活 |
| DP | 完整模型副本 | 独立批次并发，单卡权重不变 |
| EP | 路由专家 | 同一 EP 组的不同卡处理独立注意力批次，交换路由 Token |
| CP | Prefill 序列和 Decode KV | 环形交换 KV，分布式合并 Softmax |
| PCP | 额外的 Prefill 分片 | 复制常驻 KV，Decode 不增加分片 |
| DCP | TP 内的 KV 副本 | 沿上下文分片，不额外占卡 |

TP 需整除 Q 头数和使用的 FFN 中间维。KV 头数少于 TP 时，每卡至少保留一个 KV 头，要求可均匀复制。EP 必须整除路由专家总数。稠密模型仅允许 EP=1。PP 不能超过层数。

以 8 卡 TP=2、EP=4、batch=4 为例，四个注意力副本共处理 16 个请求。若有 256 个专家，每个 EP 分组位置持有 64 个专家，每个专家再沿 TP 分成两片。

## 通信假设

词表查表后执行一次 TP 归约。每个 PP 边界单向传输 2 × Token 数 × hidden 字节。专家分发与回收各一次 AllToAll。默认采用单一 link。可传入[节点拓扑](distributed.md)拆分机内与跨机时间。

按单批依次穿过 PP 阶段估算，不计微批流水重叠。因此 PP 主要解决容量限制。不同框架可能将 EP 包含在 DP 内，转换部署配置时先核对总卡数和全局批量。

[集合通信公式](kernels/collective.md) · [P2P](kernels/p2p.md) · [搜索方案](search.md)
