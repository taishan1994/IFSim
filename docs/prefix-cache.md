# Prefix Cache 与多级缓存搜索

在同一批 GPU 上切换 P、D 和混合实例，参见[固定库存下的弹性 PD 与混合部署](role-pool.md)。

需要按租户隔离前缀或预热扩容实例时，参见[开放流量下的弹性 PD 与 Agent 调度](open-pd.md)。

只根据历史访问估计未来复用次数，参见[Agent 随机仿真与尾延迟搜索](agent-mc.md)。

利用剩余请求估计淘汰和提前回读的价值，参见[Agent DAG 与任务级联合搜索](agent-dag.md)。

要把历史输出纳入前缀，并让缓存流量和 PD 共享带宽，参见[缓存链路仲裁与 Agent 多轮复用](cache-fabric.md)。

**命中相同数量的 token，为什么首 token 延迟和有效吞吐会不同？** 本地 HBM 上的前缀可以直接引用，CPU DRAM、NVMe 或其他实例上的前缀需要先搬到执行卡。等待时间还取决于复制队列和同时可执行的计算。

本页用 Qwen3.8-27B 进行纯理论回放。要求 token 命中率至少 60%，每张 P 卡最多为前缀保留 1 GiB HBM。在给定候选中，**1 GiB HBM + 1 GiB DRAM** 达到 65.625% 命中率和 214.69 个有效输出 token/s。把其中一部分换成 NVMe 后，命中率相同，有效吞吐降至 148.08 token/s。

## 1. 一条请求可以跳过多少计算

![Radix Tree 分支和 HBM、DRAM、NVMe 回读路径](prefix-tree.svg)

`Request.token_ids` 按原始顺序记录完整提示或已知的开头部分。每 B 个 token 构成 Radix Tree 的一条边。节点身份由命名空间、父路径和该块所有 token ID 共同确定。

- 已缓存 A → B → C 和 A → B → D。新请求以 A → B → D 开头，可以复用三块。以 A → E → D 开头时只能命中 A。不同父路径下的 D 不能互换。
- 只发布已经完成计算的整块。两个同时入场的冷请求不会互相命中尚未算完的数据。首个缺失块会终止查找，后面的块即使存在也不能跳过。
- 不同租户或不同提示语义使用不同的 `cache_namespace`。未给出 ID 的部分按私有输入计算。提示长度相同不代表内容相同。
- 合成请求可以设置 `shared_tokens`，令每条请求具有相同的前 S 个 token。这个参数描述输入相似度，实际命中率仍由到达顺序、已发布的块、路由和淘汰共同决定。

设提示长度为 L，已知的 token ID 数量为 K，最长连续可用路径包含 m 个块。缓存只保存中间状态，至少保留一个输入 token 计算首个输出。实际跳过的 token 数为

$$
H=B\min\left(m,\left\lfloor K/B\right\rfloor,\left\lfloor(L-1)/B\right\rfloor\right)
$$

例如 B=8、L=33，若前 32 个 token 全部可用，则 H=32，只需计算 1 个输入 token。如果 L=32，则最多跳过 24 个，重新计算最后 8 个。最后一块需要产生 logits。模型没有额外缓存 logits。

### 复现一次分叉

```python
from ifsim import Model, PrefixCacheConfig, Request, predict

m = Model(128, 2, 8, 2, 16, 256, 512, 4096)
cache = PrefixCacheConfig(block_tokens=8, hbm_bytes=8192, trace=True)
trace = [
    Request("a", 17, 1, 0,   token_ids=[1]*8+[2]*8),
    Request("b", 17, 1, 0.1, token_ids=[1]*8+[3]*8),
    Request("c", 17, 1, 0.2, token_ids=[1]*8+[2]*8),
]
r = predict(m, requests=trace, prefix_cache=cache)
print([(x["id"], x["cache_hit_tokens"]) for x in r.requests])
# [('a', 0), ('b', 8), ('c', 16)]
```

命中后，Planner 用 H 作为首轮的历史长度，按 L−H 个新 token 重新计算线性投影、FFN、注意力、GDN 和输出算子。后续查询仍需访问已命中的历史 KV。直接将原始 TTFT 乘以未命中比例会遗漏历史读取、分块形状变化和复制等待。

## 2. 一个缓存块占多少空间

`block_tokens` 是全局位置数，必须为物理页跨度 `block × CP × DCP` 的整数倍。使用[分片映射](kv-reshard.md)计算一个块在各卡的字节。TP、PP、CP、PCP、DCP 和 KV 精度都会影响容量。

设每张卡保存的块大小为 v，最忙卡的块大小为 M，整组物理副本字节之和为 V。HBM 预算按单卡，DRAM 和 NVMe 预算按单个 DP 副本的 EP 位置设置。

$$
M=\max_g v_g,\qquad V=\sum_g v_g
$$

$$
N_{HBM}=\lfloor C_{HBM}/M\rfloor,\quad
N_{DRAM}=\lfloor C_{DRAM}/V\rfloor,\quad
N_{NVMe}=\lfloor C_{NVMe}/V\rfloor
$$

三层采用独占式存放。单个位置的同一块只在一个持久层中保存。不同实例可以保留各自副本。

模型 | 每块保存的数据
---|---
GQA | 每个 KV 头的 K 和 V，按实际分片与副本计数
MLA / DSA | 压缩 latent、RoPE、索引向量及配置的量化 scale
GDN | 每个可恢复边界的 FP32 递归状态和卷积历史，大小与块内 token 数无关
混合模型 | 全注意力层 KV 加上各个递归层的边界快照

### Qwen3.8-27B 单卡手算

BF16、每块 1024 个 token，16 层全注意力，48 层 GDN。每层每 token 的 K/V 合计 4096 B。

- 全注意力部分为 16 × 1024 × 4096 = 67,108,864 B。
- GDN 递归和卷积状态合计 154,927,104 B。
- 每块总计 222,035,968 B。0.5 GiB 可以容纳 2 块，1 GiB 为 4 块，1.5 GiB 为 7 块。

混合模型需要在每个可复用边界获得完整 GDN 状态，回放会把覆盖已知前缀的 Prefill 切到对应块边界。块越小，可能复用的边界越多，递归快照和额外计算轮次也越多。

HBM 池按配置全额预留。已被活跃请求直接引用的本地页保持锁定，避免重复计算该部分私有页。滑窗按保守的私有工作集估算，块不得超过窗口。冷层和跨实例读取进入请求私有工作区。未命中后新发布的块与当前请求私有页按独立空间保守计价。显存检查还包括权重、运行时工作区和原有 `reserve`。

## 3. 卸载、回读和异步预取

路径 | 传输顺序 | 计入的链路字节
---|---|---:
本地 HBM | 直接引用并锁定 | 0
CPU DRAM | 主机到 GPU | V
NVMe | NVMe 到 DRAM，再到 GPU | 2V
其他实例的 HBM | 通过共享对端链路读取 | V
向冷层卸载 | GPU 到 DRAM，必要时再到 NVMe | 每段 V

每条主机链路和存储链路按所属副本及 EP 位置排队，跨卡前缀复制共用一条对端队列。同一链路双向复用 FIFO。若数据就绪时刻为 a，链路空闲时刻为 f，带宽 b 使用十进制 GB/s，启动延迟 α 使用 μs，则该段完成时刻以 ms 表示为

$$
t_{end}=\max(a,f)+\frac{\alpha}{1000}+\frac{V}{10^6 b}
$$

NVMe 回读时将第一段完成时刻作为第二段的就绪时刻。前缀涉及多个块时，请求必须等到所有需要的块都已就绪。每个块会比较本地和可用的远端来源，选预计就绪最早的副本。试算候选不会消耗真实带宽。

- `prefetch=True` 允许请求入场后开始预取。计算槽和源槽允许时，其他已就绪的提示可以先行计算。没有利用未来尚未到达的请求。
- `prefetch=False` 在当前 P 轮次结束后入场，同一副本本轮等待所有已接纳请求的缓存就绪。
- 新块可以触发旧块向冷层迁移。写回完成之前保留源槽。已登记的块即使可被查到，读取也必须等待其实际就绪时刻。请求完成后的后台写回只统计其传输量，若没有后续请求等待它，不延长服务完成时间。

例如一次请求命中 32 个 token，B=8。其中 16 个在 HBM，8 个在 DRAM，8 个在 NVMe。每块 2048 B。需要搬运的链路字节为 2048 + 2 × 2048 = 6144 B。对同一时段的不同队列要按依赖关系计价，不能把每段等待简单相加。

### 淘汰与回迁

优先保留仍有子块的父路径，不淘汰正在使用的本地页。冷层有空间时，优先将受压层的候选下放。所有层已满时，从未锁定的叶节点中选择可以释放的块。若新块只能通过删除它自己的父节点才能容纳，则放弃此次写入。

策略 | 优先淘汰 | 时间相同时的处理
---|---|---
`lru` | 最久未访问 | 按确定的访问序号排序
`lfu` | 累计使用次数少 | 同频时淘汰更久未访问者
`cost` | 估计重算时间 × 使用次数较小 | 同分时按访问时间排序

重算时间用生成该块的计算轮次孤立耗时乘以块长，再除以本轮总查询 token 数，属于均摊近似。冷块被重新使用后，若本地 HBM 有可替换位置且相关读取已结束，可将其提升回 HBM。

## 4. 单池、跨实例与 PD 分离

- **单池**。使用 `predict(..., prefix_cache=cache, requests=trace)`。同一副本复用一套设备，先处理已接纳的提示，再推进 Decode，计算不重叠。不会生成额外 P→D 流量。独立 DP 副本可并行运行。
- **跨实例共享**。设置 `sharing=True` 时，各 P 副本和 EP 位置可以读取其他位置的 HBM。DRAM 和 NVMe 保留在本地。关闭后仍可命中本地缓存。
- **路由**。`cache_aware` 优先匹配连续块最多的可接纳位置，再比较预计缓存就绪时间，最后按负载打破平局。单池在 `PrefixCacheConfig.route_policy` 设置，分离部署在 `PDConfig.route_policy` 设置。可与 `least_loaded` 和 `round_robin` 对比。
- **PD 分离**。首个新块提交给 D 时也包含先前命中的历史。D 端没有独立的持久前缀目录，因此不能从 P 的命中量中直接扣除 P→D 字节。滑窗只传最后有效行，GDN 最终状态按[逐层传输规则](pd-resources.md)处理。

## 5. 联合搜索命中率、显存和有效吞吐

设第 i 条请求的输入、输出和命中长度分别为 L、O 和 H。token 命中率按 token 加权，请求命中率只要求命中至少一个整块。

$$
R_{token}=\frac{\sum_i H_i}{\sum_i L_i},\qquad
R_{request}=\frac{\sum_i[H_i>0]}{N}
$$

当某条请求的 TTFT 和每次输出间隔都满足限制时，令 A=1，否则 A=0。有效吞吐以完整服务时长 T 秒为分母，所有超时请求消耗的时间仍计入。

$$
\max G=\frac{\sum_i A_i O_i}{T},\qquad
R_{token}\ge R_{min},\quad C_{HBM}\le C_{max}
$$

`objective="goodput"` 允许部分超时，剔除有效吞吐为零的方案。`objective="throughput"` 要求全部达标。各候选必须使用相同的共享前缀工作负载。通过 `cache_configs` 同时枚举缓存大小、块长、预取、共享和淘汰策略。它与固定的 `prefix_cache` 二选一。

### B200 + H200 复现

[PD 配置](https://github.com/taishan1994/IFSim/blob/main/examples/serving/prefix-pd.json) · [五组缓存候选](https://github.com/taishan1994/IFSim/blob/main/examples/serving/prefix-pools.json) · [Python 脚本](https://github.com/taishan1994/IFSim/blob/main/examples/serving/prefix_search.py) · [完整 CSV](https://github.com/taishan1994/IFSim/blob/main/examples/serving/prefix-search.csv)

1 张 B200 做 P，1 张 H200 做 D。8 个请求、闭环并发 4，输入 8192、输出 32，共享开头 6144 个 token。P 每次处理一条提示，D 最多驻留 4 条。分块 1024，BF16，理想 Roofline。假设 P→D 带宽 100 GB/s、DRAM 32 GB/s、NVMe 7 GB/s，启动延迟为零。TTFT ≤ 600 ms，所有输出间隔 ≤ 30 ms。

HBM / DRAM / NVMe (GiB) | token 命中率 | 实算输入 token | 最大 TTFT (ms) | 违约请求 | 有效输出 token/s
---|---:|---:|---:|---:|---:
0 / 0 / 0 | 0% | 65,536 | 820.53 | 2 | 96.85
0.5 / 0 / 0 | 21.875% | 51,200 | 670.28 | 1 | 136.51
0.5 / 0.5 / 1 | 65.625% | 22,528 | 615.80 | 1 | 148.08
1 / 1 / 0 | 65.625% | 22,528 | 404.67 | 0 | 214.69
1.5 / 0 / 0 | 65.625% | 22,528 | 363.04 | 0 | 226.87

首条请求冷启动，其余 7 条各命中 6144 个 token。因此实际命中率为 7 × 6144 / (8 × 8192) = 65.625%，低于单条输入的共享比例 75%。1 GiB HBM 可容纳 4 个块，另有 2 个块从 DRAM 读取，累计回读 7 × 2 × 222,035,968 = 3,108,503,552 B。三级配置的回读链路字节增加到 9,325,510,656 B。

下列第一条命令保留所有候选结果。第二条限定单卡缓存 HBM ≤ 1 GiB、命中率 ≥ 60%，剩余两个方案中 1 GiB HBM + 1 GiB DRAM 排名第一。

```bash
python examples/serving/prefix_search.py
python -m ifsim search examples/models/qwen3.8-27b --pd examples/serving/prefix-pd.json --cache-configs examples/serving/prefix-pools.json --device h200 --cards 2 --batches 4 --prompt 8192 --output 32 --prefill-chunk-size 1024 --max-ttft-ms 600 --max-tpot-ms 30 --min-cache-hit-rate 0.6 --max-cache-hbm-bytes 1073741824 --objective goodput
```

### 如何核对报告

字段 | 口径
---|---
`requests[].cache_tiers` | 本地 HBM、DRAM、NVMe 和对端各自命中的 token 数
`requests[].computed_prompt` | 本次实际执行的新输入长度
`requests[].cache_fetch_ms` | 入场至缓存就绪的间隔，包含排队
`metrics.prefix_cache.overlap_request_ms` | 缓存等待与本副本 P 计算重叠的请求时间之和
`capacity_blocks`、`peak_blocks` | 各层每个位置的块容量与单个位置最大占用
`evicted_blocks`、`rejected_blocks` | 已驻留块被移除的次数，以及因空间或父路径受限未写入的新块数
`offload_bytes`、`reload_bytes`、`peer_bytes` | 分链路累计字节，NVMe 经主机中转计两段
`timeline` | 打开 `trace` 后按 `cache_offload`、`cache_reload`、`cache_peer`、`cache_evict` 查块号和时间

## 6. 适用范围

未配置 `topology` 时，基础模型回放已知提示前缀，不生成实际 token，也不会猜测上一轮输出是否成为下一轮输入。跨轮复用需要下一条请求提供相同的已知前缀。旧参数 `prefix`、`cached_tokens` 和 `kv_source` 不与动态前缀缓存叠加。

各层按等长块分配，索引元数据和主机中转区未单独扣减容量。基础模式的缓存卸载、回读和对端复制使用独立的理论队列，不与 P→D 传输共同竞争同一网卡或内核 HBM。单池模式采用分阶段执行，未叠加混合批次抢占。表内数值为指定候选和假设下的理论估计，未使用 GPU 实测。
