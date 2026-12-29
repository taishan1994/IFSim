# 上下文并行与 Ring Attention

**同一请求可以由多张卡共同处理。** Prefill 切分查询位置，Decode 切分历史 KV。两者收益不同。下面用 Qwen3-8B 和 Qwen3.8-27B 对照，追踪每卡的计算、通信和显存如何进入 TTFT 与 TPOT。

[分片 KV 迁移、嵌套 Split-KV 与 MLA 并行](sharded-kv.md)提供跨副本复制和分层 Softmax 归约的推导与算例。

## 先选并行维度

| 参数 | Prefill | Decode | 是否增加物理卡 |
|---|---|---|---|
| `cp` | 分片查询，沿环传 KV | 保留 KV 分片，合并局部结果 | 是 |
| `pcp` | 在 CP 之上增加查询分片 | 保留 CP 组内相同的 KV 副本，重复执行 Decode | 是 |
| `dcp` | 有历史时补齐 TP 内缺失的 KV | 复用拥有相同 KV 头的 TP 成员，交换 Q 和局部结果 | 否 |

这是 IFSim 的部署约定。若运行框架在 Prefill 后仍保留同一组卡的 KV 分片，用 `cp` 表示这组卡。三个参数默认均为 1。令 P 为 Prefill 的组大小，K 为常驻 KV 的分片数。

$$
P=CP\cdot PCP,\quad K=CP\cdot DCP
$$

$$
N=TP\cdot PP\cdot DP\cdot EP\cdot P,\quad R=B\cdot DP\cdot EP
$$

B 是本地批量。CP 组内各卡共同服务同一批请求，吞吐分子不会乘 P。DCP 必须整除 TP。普通 MHA 和 GQA 还要求 DCP 整除每个 KV 头的 TP 副本数。MLA 和 DSA 在 TP 组内共享压缩历史。以 4 个 KV 头、TP=8 为例，每头有 2 个副本，允许 DCP=2。TP=4 时每头仅有一个副本，不能使用这一方案。

## 调用通用 Planner

```bash
python -m ifsim predict examples/models/qwen3-8b --device b200 --cp 2 --prompt 8192 --output 1024 --block 16 --exact-decode --json
python -m ifsim predict examples/models/qwen3.8-27b --device b200 --tp 8 --dcp 2 --prompt 8192 --output 1024 --block 16 --exact-decode --json
python -m ifsim search examples/models/qwen3.8-27b --device b200 --cards 8 --batches 1 --dp-sizes 1 --cp-sizes 1 2 4 --pcp-sizes 1 2 --dcp-sizes 1 2 --prompt 8192 --output 1024 --limit 10
```

搜索时只有显式提供的候选参与枚举。固定 8 卡仍允许不同 TP、PP 和 EP 组合。需要严格控制其他维度时可直接对两个 Plan 调用 predict。

```python
from ifsim import DEVICES, Model, Plan, predict

m = Model.from_hf("examples/models/qwen3.8-27b")
for dcp in (1, 2):
    p = Plan(tp=8, dcp=dcp)
    r = predict(m, p, device=DEVICES["b200"], prompt=8192, output=1024,
                block=16, exact_decode=True)
    print(p.cards, r.peak.cache / 2**20, r.ttft_ms, r.tpot_ms)
    print(r.decode_work["history_read_bytes"], r.decode_ms)
```

`analyze` 给出每卡平均每个位置的 KV 字节数。页对齐后的峰值查 `peak.cache` 或 JSON 中各段的 `stages[].cache`。用 `sensitivity` 扫描 cp、pcp 或 dcp 时，总卡数约束可通过 `search` 单独控制。

## Prefill 如何走完一个环

### 1. 逐行确定因果计算量

设本轮新输入 n 行，前面已有 a 行。每张卡按位置轮转取得一条查询序列，编号从 0 开始。历史位置也按相同的全局位置规则分条。最后一个查询所在的卡既有最多的行，其每行可见的 KV 数之和也最大。用这张卡估算关键路径。

$$
q=\lceil n/P\rceil,\quad A=q(a+n)-Pq(q-1)/2
$$

例如 a=0、n=11、P=4。表内数字是每行可见的 KV 数，已计入当前行。

| 卡 | 查询位置 | 可见 KV 数 | 有效位置对 |
|---|---|---|---:|
| 0 | 0、4、8 | 1、5、9 | 15 |
| 1 | 1、5、9 | 2、6、10 | 18 |
| 2 | 2、6、10 | 3、7、11 | 21 |
| 3 | 3、7 | 4、8 | 12 |

总计 66 对，关键卡 21 对。直接除以 4 得到的 16.5 对会低估时间。设 h 为 TP 后本地查询头数，d 为头维度。每对位置的 QK 和 PV 各消耗 2d FLOP。

$$
F_{prefill}=4BhdA
$$

稠密全注意力模型中，Embedding、QKV、输出投影与 FFN 按每条请求最多 q 行计算。Decode 行保持完整。LM Head 按请求实际要求的 logits 行数保守计价。混合模型和 MoE 的处理范围见文末。

### 2. 计算每轮传输字节

设每卡 KV 头数为 g，每元素有效字节数为 w，包含量化 scale 的摊销。单行 KV 大小为 V。每个环成员先处理本地块，之后向相邻卡传递 KV，并接收下一块。P 张卡总共需要 P−1 次传递。

$$
V=2gdw,\quad U=B\lceil (a+n)/P\rceil V,\quad C_{ring}=(P-1)U
$$

按最大包长 U 统一填充，不按因果掩码裁剪网络包。环上每卡收发同时进行，按单向发送量计时。HBM 按注意力核消费的 KV 和本地缓存写入计费，未额外模拟网络 DMA 对 HBM 的争用。双缓冲占 2U 字节。PCP 通过环中收到的数据保留其 Decode 所需的 KV 副本。DCP 分片后，已有历史先在 TP 副本组内 AllGather。

$$
C_{history}=B\lceil a/K\rceil V(DCP-1)
$$

`cp_ring_kv` 和 `dcp_history_gather` 分开记账。首次 Prefill 的 a=0，因此后者为零。分块后每一轮都按真实历史重新计算。跨机同步环由最慢边限制，组跨节点时按网络带宽计价。其他集合通信使用[分层拓扑](distributed.md)。

### 3. 一边遍历一边累计 Softmax

Q 留在本卡。经过一个 KV 块就更新每行的最大值、指数和及加权向量，遍历结束后只归一化一次。无需保存完整的注意力得分矩阵。

ideal 使用有效位置对。flash 和 paged 对每组 Q Tile 取最后一行可见的 KV 数，按环的每条分片分别向上取整到 KV Tile 大小。两种 Tile 尺寸的乘积再乘遍历次数，得到填充后的位置对数。paged 以当前逻辑页覆盖范围估计一次页表遍历。可用 `kernel_details=True` 对照 `attention.pairs`、`padded_pairs`、`kv_tiles` 与 `ring_steps`。

## Decode 如何合并各卡结果

### 1. 将同一查询送到对应的 KV 分片

CP 成员已有同一份 Q。DCP 成员虽然原先持有同一 KV 头，却负责不同 Q 头。先用 BF16 AllGather 收齐这些查询。令 H 为汇集后的查询头数，L 为本步包含当前 Token 的总长度。

$$
H=h\cdot DCP,\quad C_Q=2Bhd(DCP-1)
$$

$$
F_{decode}=4BHd\lceil L/K\rceil,\quad M_{read}=BV\lceil(L-1)/K\rceil
$$

当前 K/V 可从片上使用，历史读只计 L−1 个位置。当前行另由 `cache_store` 写入所属分片。每项取负载最大卡的上界。DCP 减少重复读取的 KV，同时每个分片要处理更多 Q 头，因此不能把所有计算量再除一次 DCP。

### 2. 交换 FP32 局部统计量

对一个查询头，分片 j 内的得分和 Value 分别为 s 和 v。定义局部最大值、分母和未归一化的分子向量。

$$
m_j=\max_i s_{ji},\quad l_j=\sum_i e^{s_{ji}-m_j},\quad u_j=\sum_i e^{s_{ji}-m_j}v_{ji}
$$

每个状态有 d+2 个 FP32 数。先在 DCP 组内收齐局部状态，再在 CP 组内交换已经拼接的状态。空分片的分子分母贡献均为零。

$$
S=4BH(d+2),\quad C_1=S(DCP-1),\quad C_2=S\cdot DCP(CP-1)
$$

总流量 C₁+C₂ = S(K−1)。局部核写 S 字节，合并核读取 KS 字节，写出 2BHd 字节。分布式状态工作区为 KS，DCP 还保留汇集的查询。K=1 跳过分布式合并。

### 3. 只执行一次全局归一化

$$
m=\max_j m_j,\quad z_j=e^{m_j-m},\quad y=\frac{\sum_j z_j u_j}{\sum_j z_j l_j}
$$

例如两个分片各只有一个得分，分别为 0 和 ln 3，值为 2 和 10。局部输出直接平均会得到 6。按全局权重 1 和 3 合并后得到 8。实现复用单卡 [Split-KV 的归约公式](attention-backends.md)，每头 K 次指数、一次倒数。归约后每个 TP 成员仅将自己负责的头送入输出投影。

单层 Decode 的串行时间依次包含 `dcp_query_gather`、`attention`、`dcp_partial_gather`、`cp_partial_gather`、`cp_softmax_merge` 及 `cache_store`。本地计算按资源上界取最大时间，通信按各段字节数除以对应带宽。总时间已经包含这些项，不能再次叠加报告中的通信小计。

## KV Cache、页对齐和动态调度

设物理页有 b 行。每组 K 卡的一组页覆盖 bK 个逻辑位置。每条请求分配的最大位置数为输入 I 加输出 O 减一。若有共同前缀 f，只有填满整组的页可以复用。对某 PP 段的全注意力层数 D，静态同长批次的容量为

$$
J=B\lceil(I+O-1)/(bK)\rceil-(B-1)\lfloor f/(bK)\rfloor
$$

$$
M_{KV}=JbDV
$$

页表按请求独立计算。连续批处理对每条请求分别向上取整，再累加到单卡页预算。例子中 b=4、K=2，9 个位置需要两组页，每卡预留 8 行。每卡只有 2 页时足够容纳这条请求。Prefill 与 Decode 混批时，调度器仍用全局 Token 数扣预算，各自的注意力按真实长度计算。图池、量化工作区、权重和 GDN 状态另外计入[显存预算](memory.md)。

## B200 上的可复算案例

一个请求，输入 8192、输出 1024，BF16，物理页 16 行，默认 ideal 和设备链路带宽。运行 `python examples/distributed/context_parallel.py` 重建 [CSV](https://github.com/taishan1994/IFSim/blob/main/examples/distributed/b200-context.csv)。逐步计算 1023 次 Decode 后取平均。全部数值都是理论估算。

| 模型 | 部署 | 卡数 | 每卡 cache MiB | TTFT ms | TPOT ms |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | 单卡 | 1 | 1296 | 64.251 | 2.134 |
| Qwen3-8B | CP=2 | 2 | 648 | 32.878 | 2.051 |
| Qwen3-8B | PCP=2 | 2 | 1296 | 32.878 | 2.134 |
| Qwen3-8B | CP=4 | 4 | 324 | 17.192 | 2.011 |
| Qwen3-8B | CP=2，PCP=2 | 4 | 648 | 17.192 | 2.051 |
| Qwen3.8-27B | 单卡 | 1 | 723.75 | 204.805 | 6.774 |
| Qwen3.8-27B | CP=2 | 2 | 435.75 | 203.066 | 6.738 |
| Qwen3.8-27B | TP=8 | 8 | 162.469 | 52.639 | 0.865 |
| Qwen3.8-27B | TP=8，DCP=2 | 8 | 90.469 | 52.639 | 0.856 |

**手算 Qwen3-8B 的 CP=2。** 每行 2 × 8 × 128 × 2 = 4096 字节。每层环发送 4096 行，共 16 MiB。36 层累计 576 MiB。每卡实际分配 288 页 × 16 行 × 4096 字节 × 36 层 = 648 MiB。Decode 还要读取完整的本地权重，所以 TPOT 的降幅比 KV 容量小。

**Qwen3.8-27B 为什么差异更小。** 单卡 cache 包含 576 MiB 全注意力 KV 和 147.75 MiB 固定 GDN 状态。CP=2 只把前者减半。全注意力输出还需 AllGather 还原完整序列，其他层继续重复执行。TP=8 时 GDN 状态缩为约 18.469 MiB，DCP=2 将另外 144 MiB 的 KV 减至 72 MiB。

## 选择 Prefill 算法

```bash
python -m ifsim search examples/models/qwen3-8b --device b200 --cards 4 --cp-sizes 4 --batches 1 --prompt 8192 --output 2 --cp-algorithms ring contiguous zigzag ulysses --ring-overlaps 0 0.8 --limit 7
```

Python 对应固定参数 `cp_algorithm`、`ring_overlap`，搜索参数 `cp_algorithms`、`ring_overlaps`。可从 `execution.context` 区分候选。默认 ring 和零重叠沿用原公式。

- contiguous 按连续区间切分。zigzag 从两端配对，先均分行数，每卡从前端拿较大的一半，从后端拿另一半。每轮历史按位置轮转分配。各卡因果负载为所持查询的可见行数之和，最大值除以均值记作 `cp_pair_imbalance_max`。32 行四卡时连续分片分别为 36、100、164、228 对，Zigzag 均为 132 对。
- ulysses 先用 AllToAll 将序列分片变为头分片，完成所有位置的本地 Attention 后再反向交换输出。TP 后的 h 和 g 都需整除 P。每卡 BF16 查询缓冲 Q 为 2Bhd × ceil(n/P)，KV 包为 U，两次发送量为 (Q+U)(P−1)/P 与 Q(P−1)/P。PCP 另补齐本地缓存副本。两次交换存在前后依赖，搜索跳过非零 Ring 重叠配置。
- 环形策略在关键卡上按各步有效位置对占比分摊核时间。每一步隐藏时间为重叠比例乘以当前步计算和下一包传输耗时的较小值，末步为零。比例取 0 到 1，是理论假设。原始、隐藏、暴露时间分别见 `ring_raw_ms`、`ring_hidden_ms`、`ring_exposed_ms`。仅暴露部分进入时延，传输字节不打折。

上例在 0.8 重叠假设下，连续、轮转、Zigzag 的 TTFT 依次为 18.035、16.386、16.385 ms。Ulysses 为 17.442 ms。这里采用关键卡平均算力近似，未模拟逐步跨卡同步偏差。

## MLA、DSA 和滑动窗口

本节先以独立 CP 组为例。保持默认算法参数，报告显示 `prefill=kv_shard`。查询在各卡复制，位置 i 归 i mod CP 所有。每行可见区间为 [max(0,i+1−W), i]。每个所有者按实际可见行数累计工作，取最大的卡计价，窗口外不驻留。MLA 和 DSA 可进一步结合 [PCP 与 DCP](sharded-kv.md)。

- MLA 的 Prefill 重建行数为每请求 ceil((min(a,W−1)+n)/CP)，每对位置的 FLOP 为 2 × 本地头数 × (nope + rope + value)。Decode 改为 2 × 本地头数 × (2 × latent + rope)，合并向量宽度从 value 变为 latent，合并后再展开 V。
- DSA 先给本地可见索引打分。若某行可见 L 个位置，每卡最多提交 c=min(TopK,ceil(L/CP)) 个候选，每个 FP32 分数和 ID 合计 8 字节。每卡发送 8c(CP−1) 字节，再从 CP × c 项中选全局 Top-K。具体布局按位置归属统计，scattered 用均衡近似。可继续计入[排序、跨查询融合与随机访存](kv-reshard.md)。
- 例如 L=8，CP=2，Top-K=3，每卡打分 4 项，最多交换 24 字节，合并成全局 3 项。recent 布局下最忙卡只需处理其中 2 项。报告里的 `cp_topk_gather`、`cp_topk_merge` 与注意力归约分别计时。分块后端按 Tile 内可见位置并集的上界估算。

## 混合模型的状态交接

```bash
python -m ifsim search examples/models/qwen3.8-27b --device b200 --cards 2 --cp-sizes 2 --cp-algorithms ring handoff --batches 1 --prompt 8192 --output 1024
```

`handoff` 按时间连续分片。投影、FFN 和 Gated GQA 的 Gate 在本地分片执行，Attention 用连续分片的环。GDN 的卷积和递推沿时间顺序串行，逐段计算实际长度对应的卷积和向上对齐到 GDN Chunk 的 Delta 成本。后续段必须读取前段状态。

每层每请求需交接的字节 S 等于 FP32 矩阵 4 × 值头数 × 键维 × 值维，加上 BF16 卷积状态 2 × 通道数 × 卷积槽数，头数均为 TP 后的本地值。若有 J=min(n,P) 个非空段，关键路径传递 (J−1)S 字节。末段用树形广播同步最终状态，另计 ceil(log₂P)S 字节。下一轮各成员都有初态，Decode 不再串行交接。

上例中 48 层累计交接和广播各 147.75 MiB。默认复制路径的理论 TTFT 为 203.066 ms，交接路径为 106.623 ms，主要来自投影与 FFN 切分。状态容量和 Decode 耗时保持一致。

## 多维搜索与卡位排布

```bash
python -m ifsim search examples/models/qwen3-8b --device b200 --cards 8 --batches 1 --prompt 8192 --output 2 --tp-sizes 2 --pp-sizes 1 --cp-sizes 4 --per-node 4 --node-gbs 100 --gpu-gbs 50 --rank-orders tp_first cp_first
```

Python 用 `tp_sizes`、`pp_sizes` 和 `rank_orders` 配合其余并行维度的候选。固定预测可传 `Topology(4,100,50,"cp_first")`。TP 优先时，TP 相邻成员的物理卡编号相差 1，CP 相差 TP。CP 优先时，TP 相差 P，CP 相差 1。EP 相邻成员始终相差 TP × P。DCP 沿 TP 维在同一 KV 副本组内交换。

例中 TP 优先时，环跨节点，整模型 TTFT 约 27.81 ms。CP 优先时，环留在节点内，但 TP 的两次层内归约都要跨节点，TTFT 约 57.82 ms。两者的算子工作和卡数相同。查看 `execution.context` 的步距和各算子的 .inter 项可以复核差异。

## 连续批处理与按轮选型

运行 [examples/distributed/context_scheduling.py](https://github.com/taishan1994/IFSim/blob/main/examples/distributed/context_scheduling.py) 可复算算法、稀疏、混合、拓扑和动态五组示例。动态部分如下。

```python
from ifsim import DEVICES, Model, Plan, Request, predict

r = predict(Model.from_hf("examples/models/qwen3-8b"), Plan(batch=2, cp=2),
            device=DEVICES["b200"], requests=[Request("a",16,4), Request("b",160,2)],
            cp_algorithm="auto", cp_chunk_sizes=[32,64],
            cuda=dict(cuda_graph=True, graph_pool="private"),
            target_ttft_ms=2000, target_tpot_ms=30)
for x in r.timeline:
    print(x["cp_layout"], x["cp_candidates_ms"], x["cp_chunk"])
```

CLI 对应 `--cp-algorithm auto --cp-chunk-sizes 32 64`，配合 `--requests` 的请求数组。固定物理组和 KV 所有权，避免逐轮迁移。auto 适用于 P 大于 1 的全局 MHA、GQA 和混合 GDN。MLA、DSA 和滑窗可以保留原来的 CP 算法，仅扫描 Chunk 上限。

1. 对每个上限，先由现有 [TTFT 与 TPOT 调度器](dual-slo.md)试算可行批次。每次试算按实际的查询、历史和 Decode 数，比较轮转、连续和 Zigzag。头数可整除且未启用环重叠时加入 Ulysses。混合 GDN 还会加入 handoff。
2. 分别试算模型时间、图提交和显存池。排除放不下的方案，在当前批次上先取总时间最短的算法，同分时取显存更小者。纯 Decode 只计一次。各算法拥有独立图签名，仅实际执行的图提交池增长。
3. 各上限之间优先避免 TPOT 超时和 TTFT 风险，再比较参与请求数、每毫秒处理的 Token 数及轮次耗时。固定 `prefill_chunk_size` 仍是硬上限。候选上限和实际处理量分别记录，已完成的请求按实际 Token 时间验收 SLO。

| 轮次 | 总 Token | 选择的每请求上限 | 布局 | 理论耗时 ms |
|---|---:|---:|---|---:|
| 1 | 80 | 64 | ring | 2.0245 |
| 2 | 65 | 64 | ring | 2.0215 |
| 3 | 33 | 32 | ulysses | 2.0017 |
| 4 | 2 | 32 | decode | 1.9719 |

末轮无 Prefill，记录的上限不影响执行。显式候选数越多，离线搜索时间越长。策略只比较当前可见请求和候选集合，不保证整条未来轨迹最优。

## 适用范围

- 支持全局 MHA、GQA 和 Gated GQA。混合 GDN 与 MoE 默认采用保守路径，保留完整的非注意力计算及状态，按 `cp_output_gather` 计入输出还原。混合模型还可显式选择 handoff。未模拟 CP 与专家路由融合。
- 分片 KV 支持跨 EP 和 DP 迁移，源端和目的端必须保持相同的并行维度与分片布局。
- 默认同步环、通信与计算串行，可显式指定逐步重叠比例。环模型不另计网络启动延迟。未计采样后 Token 广播、链路拥塞或跨流隐藏。实际收益取决于实现、拓扑和负载，不能把表中数值视为实测性能。
