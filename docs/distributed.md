# 跨机通信与并行效率

## 建立可复算的拓扑

```bash
python -m ifsim analyze examples/models/qwen3-8b --tp 8 --per-node 4 --node-gbs 50 --gpu-gbs 50
python -m ifsim search examples/models/deepseek-v32 --cards 8 --dtype int4 --routing uniform --per-node 4 --node-gbs 100 --gpu-gbs 50 --batches 1 4
```

三个拓扑参数需一起提供，依次为每节点卡数、每台机器总单向出口 GB/s、单卡网络上限 GB/s。机内速率沿用 Device.link。若不指定拓扑则沿用单链路模型。

默认连续 rank 排布，TP 维变化最快，然后是 CP、PCP、EP、PP、DP，DCP 在 TP 内分组。也可选择 [CP 优先排布](context-parallel.md)。跨节点时要求组与节点边界对齐。跨越部分节点的非均匀组无法表示，搜索会跳过。例中 TP=8 覆盖两台机器，每卡可用 12.5 GB/s。若改为 TP=4、DP=2，两个 TP 组各在一台机器内，无跨机归约。

| 类别 | 流量分配 |
| --- | --- |
| TP AllReduce | 按[三阶段分层算法](unified.md#multi-node)拆分。组大小 p、每节点参与 g 卡时，远端流量占已计总量的 (p−g)/(g(p−1)) |
| [Ring Attention](context-parallel.md) | 同步轮次按最慢一条边计价。环跨节点时，每轮采用跨节点速率 |
| CP / DCP AllGather | 按各自组大小及节点内成员数分层，先 DCP 后 CP |
| EP AllToAll | 本机 EP 组内有 g 个位置、共 e 个位置，排除自身后远端占比为 (e−g)/(e−1) |
| PP P2P | 分别计数同机和跨机边界，每跨一个边界传一次完整本地激活 |
| DP | 副本间没有常规前向同步 |

单卡通信组没有流量。网络上限按 min(单卡上限, 节点出口 / min(每节点卡数, TP×CP×PCP×EP)) 计算。假设同阶段对应的 rank 同时传输，不模拟交换机拥塞。分层通信的时间串行相加。JSON 中查看 `prefill_ms`、`decode_ms` 的 .intra 与 .inter，以及对应 work 的 intra_bytes、inter_bytes。

## 复算一个集合通信

```python
from ifsim import Plan, Topology, collective

p = Plan(tp=8)
net = Topology(4, 50, 50)
volume = collective("all_reduce", 32_000_000, p.tp).link_bytes
local, remote = net.traffic(p, "attention_reduce", volume, 1)
print(local, remote, 1e6*(local/450e9 + remote/net.network_rate(p)))
```

应分别得到 48 MB、8 MB、746.67 μs。traffic 接收已折算过集合通信系数的单卡流量。每个阶段的本地时间与跨机时间只加一次。

## 强扩展与弱扩展

```python
from ifsim import Model, Plan, scaling, pipeline
m = Model.from_hf("examples/models/qwen3-8b")
print(scaling(m, [Plan(batch=4), Plan(tp=2, batch=4), Plan(tp=4, batch=4)]))
print(scaling(m, [Plan(batch=4), Plan(dp=2, batch=4)], mode="weak"))
print(pipeline([0.004, 0.006, 0.005], microbatches=8))
```

强扩展固定全局请求数，此时吞吐比等于基准时间除以新时间。弱扩展固定每卡请求数。两者的效率均为吞吐比除以卡数比。基准是列表首项，所有方案需能放入显存。若单卡放不下，可从最小可行卡数开始。

## 流水线气泡

假设每个微批按相同顺序经过各段，阶段时间固定且已包含边界传输，段间可以流水执行。

$$
T=\sum_i t_i+(M-1)\max_i t_i,\qquad
\rho_{\mathrm{idle}}=1-\frac{M\sum_i t_i}{PT}
$$

上例首个微批需要 15 ms，此后每 6 ms 完成一个，共 57 ms，平均阶段空闲比例约 29.82%。等时阶段退化为 (P−1)/(M+P−1)。此函数用于独立前向微批，不能自动处理跨步自回归依赖。主预测仍按单批串行经过 PP。

[物理拓扑源码](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/distributed/topology.py)
