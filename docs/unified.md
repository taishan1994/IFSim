# 从一个算子到多机推理的统一公式

把同一个模型从 1 张卡扩展到 8 张卡，哪些工作量会降到八分之一？哪些数据仍然每卡都要读？当 8 张卡分在两台机器上，哪一步需要经过网卡？回答这三个问题，就能从单个矩阵乘法推导到一次请求的完成时间。

**先按分片后的形状算工作量，再用硬件速率换算成时间，最后沿执行依赖合并时间。** 下面四层使用同一套公式，变化的是每个节点负责的工作和节点之间的依赖。

| 层级 | 建模对象 | 增加的约束 | 要回答的问题 |
| --- | --- | --- | --- |
| L1 算子 | 一次 GEMM 或 Attention | 算力、显存带宽 | 算得慢还是读得慢？ |
| L2 单卡 | 一次前向传播 | 算子顺序、融合、显存容量 | 一层和整个模型各需多久？ |
| L3 单机多卡 | 分片后的前向传播 | 同步、机内链路、负载差异 | 切分节省的时间能否覆盖通信？ |
| L4 多机多卡 | 跨节点通信组 | 网卡共享、节点布局 | 哪些通信真正跨机？ |

!!! note "阅读时区分理论与软件输出"
    IFSim 1.1 支持[显式跨机拓扑](distributed.md)与[参数扫描](analysis.md)。未传拓扑时沿用单一带宽。关键路径描述通用数学模型，主预测仍按串行阶段累计。

## 1. 统一时间公式 { #time }

### 1.1 从工作量到完成时间

把执行过程表示成有向无环图。一个节点代表一段能在内部重叠使用资源的工作，边表示数据依赖或资源占用造成的先后顺序。给定执行范围 Φ，令 𝒫(Φ) 为从开始到完成的所有路径。

$$
T(\Phi)=\max_{\pi\in\mathcal P(\Phi)}\sum_{i\in\pi}\left[\alpha_i+\max_{r\in\mathcal R_i}\frac{W_{i,r}}{C_r}\right]
$$

其中工作量 W 和资源速率 C 必须使用相同的统计范围。例如，不能用单卡字节数除以整台机器的总带宽。展开 GPU 的四类资源后得到

$$
t_i=\alpha_i+\max\left(\frac{F_i}{P_i},\frac{D_i}{B_{\mathrm{HBM}}},\frac{V_i^{\mathrm{intra}}}{B_{\mathrm{intra}}},\frac{V_i^{\mathrm{inter}}}{B_{\mathrm{inter}}}\right)
$$

$$
T(\Phi)=\max_{\pi\in\mathcal P(\Phi)}\sum_{i\in\pi}t_i
$$

| 符号 | 含义 | 单位或取值 |
| --- | --- | --- |
| i、r、π | 工作节点、物理资源、执行路径 | 索引 |
| αᵢ | 无法重叠的固定开销，如一次启动 | 秒，纯 SOL 取 0 |
| Fᵢ、Pᵢ | 当前卡运算量、相应精度下的峰值算力 | FLOP、FLOP/s |
| Dᵢ、B_HBM | HBM 读写字节数、显存带宽 | Byte、Byte/s |
| Vᵢᶦⁿᵗʳᵃ、B_intra | 单卡机内传输量、机内单向带宽 | Byte、Byte/s |
| Vᵢⁱⁿᵗᵉʳ、B_inter | 单卡跨机传输量、可用单向网络带宽 | Byte、Byte/s |
| T、tᵢ | 整体时间、节点耗时 | 秒，展示时换算为 ms 或 μs |

**公式里的两个最大值含义不同。** 内层比较一个节点内可重叠的资源耗时，外层比较不同依赖路径的完成时间。若某次 AllReduce 必须等 GEMM 写完才能开始，两者就是两个串行节点。把它们放进同一个最大值会漏掉通信时间。

### 1.2 何时求和，何时取最大值

| 执行方式 | 已知耗时 | 完成时间 |
| --- | --- | --- |
| 一个算子内部理想重叠 | 计算 8 μs，访存 5 μs | max(8,5) = 8 μs |
| 两个串行算子 | 投影 8 μs，归约 5 μs | 8 + 5 = 13 μs |
| 两卡并行后同步 | 两卡分别 6、9 μs，归约 3 μs | max(6,9) + 3 = 12 μs |
| 部分重叠 | 计算 8 μs，通信 5 μs，实际重叠 2 μs | 8 + 5 − 2 = 11 μs |

对最后一种情况，可将时间线拆成独占、重叠、收尾三个节点。若两个分支共享网卡，应分配带宽、合并流量或增加串行边。只画数据依赖会让两个分支同时独占同一资源的峰值。

### 1.3 如何计算关键路径

用前驱节点的最晚完成时间作为当前节点的开始时间。没有前驱时开始时间为零。

$$
e_i=t_i+\max_{j\in\mathrm{pred}(i)}e_j,\qquad T=\max_i e_i
$$

下例中两张卡分别需要 6 和 9 μs，归约需 3 μs。按拓扑顺序遍历一次即可得到 12 μs。

```python
def critical_time(nodes):
    # 每项为 (名称, 前驱列表, 固定秒数, [(工作量, 每秒速率), ...])
    finish = {}
    for name, parents, fixed, resources in nodes:
        start = max((finish[p] for p in parents), default=0)
        duration = fixed + max((w / c for w, c in resources), default=0)
        finish[name] = start + duration
    return max(finish.values(), default=0)

print(critical_time([
    ("gpu0", [], 0, [(6e9, 1e15)]),
    ("gpu1", [], 0, [(9e9, 1e15)]),
    ("reduce", ["gpu0", "gpu1"], 0, [(1.35e6, 450e9)]),
]) * 1e6)  # 12 μs
```


## 2. L1 算子分析 { #kernel }

### 2.1 Roofline 与算术强度

一个只使用计算单元和显存的算子，没有通信，固定延迟取零。其时间下界为

$$
T_{\mathrm{kernel}}=\max\left(\frac{F}{P},\frac{D}{B_{\mathrm{HBM}}}\right)
$$

定义算术强度 I 和硬件分界点 I*，两者单位均为 FLOP/Byte。

$$
I=\frac{F}{D},\qquad I^*=\frac{P}{B_{\mathrm{HBM}}}
$$

当 I 小于 I* 时，读取数据用时更长。反之，计算用时更长。以 H100 SXM 的 BF16 峰值 989 TFLOP/s 和 3350 GB/s 为例，分界点约为 295.22 FLOP/Byte。切换精度时，应同时重新检查元素宽度和硬件峰值。

### 2.2 手算一次 GEMM

输入 A 为 m×k，权重 B 为 k×n，输出 C 为 m×n。每个输出要做 k 次乘加，每次乘加计 2 FLOP。假设两个输入各读一次，输出写一次。

$$
F=2mnk,\qquad D=w_A mk+w_B kn+w_C mn
$$

三者都使用 BF16 时，宽度均为 2 Byte。若使用 INT4 权重和 BF16 激活，仅将权重项改为 0.5 Byte，比例因子和解包开销需另计。

$$
T_{\mathrm{GEMM}}=\max\left(\frac{2mnk}{P},\frac{w(mk+kn+mn)}{B_{\mathrm{HBM}}}\right)
$$

取 m=128、n=k=4096，沿用上面的 H100 参数。

| 步骤 | 代入 | 结果 |
| --- | --- | ---: |
| 浮点运算 | 2 × 128 × 4096² | 4,294,967,296 FLOP |
| 输入、权重、输出 | 2 × (128 × 4096 + 4096² + 128 × 4096) | 35,651,584 Byte |
| 算术强度 | 4,294,967,296 ÷ 35,651,584 | 120.47 FLOP/Byte |
| 计算时间 | F ÷ (989 × 10¹²) | 4.34 μs |
| 访存时间 | D ÷ (3.35 × 10¹²) | 10.64 μs |
| 理论耗时 | 两者取大 | **10.64 μs** |

这里的 m 是一次投影处理的行数。Prefill 通常为本地批量乘输入长度，逐 Token Decode 通常等于本地批量。增加 m 可以让更多行共用同一份权重。

### 2.3 常见算子的工作量

下表令 b 为本地批量，S 为输入长度，L 为历史 KV 长度，h 为查询头数，g 为 KV 头数，d 为头维，H 为隐藏维，J 为本地 FFN 中间维，K 为激活专家数。w 表示每元素字节数，v 表示 KV 元素宽度。

| 算子 | 主要 FLOPs | 访存计数要点 |
| --- | --- | --- |
| [BMM](kernels/bmm.md) | 2bmnk | 无广播时每组都要读写矩阵 |
| [因果 Prefill](kernels/attention.md) | 2bS(S+1)hd | 4bShd + 2bSgdv 字节 |
| [Decode](kernels/attention.md) | 4bh(L+1)d | 4bhd + 2bgLdv 字节，另计新 KV 写入 |
| [SwiGLU](swiglu.md) | 6mHJ | Gate、Up、Down 三份权重，另计中间激活 |
| [MoE](moe.md) 路由专家 | 6mKHJ | 权重按不同活跃专家计，路由和交换另计 |
| [残差加法](kernels/elementwise.md) | 只估带宽 | mH 个元素两读一写，共 3mHw 字节 |
| [Embedding](kernels/embedding.md) | 只估带宽 | 查 m 行，共 mHw 字节 |

这些公式描述各自的核心操作。GQA 减少 g 可以降低 KV 流量，但不会按同一比例减少查询头的工作量。对于 [MLA](mla.md) 和 [DSA](dsa.md)，应改用压缩缓存和索引器的专用公式。

## 3. L2 单卡模型分析 { #single-gpu }

### 3.1 从算子到一层

无跨算子重叠时，执行图退化成一条路径。每个叶子算子先判断瓶颈，再沿路径相加。

$$
T_{\mathrm{GPU}}=\sum_{i=1}^{N_{\mathrm{kernel}}}\max\left(\frac{F_i}{P_i},\frac{D_i}{B_{\mathrm{HBM}}}\right)
$$

以包含两次归一化的稠密 Transformer 层为例，把两次残差操作合并记作 residual。

$$
T_l=T_{\mathrm{norm1}}+T_{\mathrm{QKV}}+T_{\mathrm{attn}}+T_{\mathrm{out}}+T_{\mathrm{norm2}}+T_{\mathrm{FFN}}+T_{\mathrm{residual}}
$$

$$
T_{\mathrm{FFN}}=T_{\mathrm{gate+up}}+T_{\mathrm{SiLU\,mul}}+T_{\mathrm{down}}
$$

IFSim 中 add_norm 已按融合访存建模，使用这一实现时不要再加同一份 residual。MoE 层将稠密 FFN 换成路由、分发、专家计算、回收、加权合并及可选共享专家。

### 3.2 从一层到一次前向

$$
T_{\mathrm{model}}=T_{\mathrm{embed}}+\sum_{l=1}^{N_{\mathrm{layers}}}T_l+T_{\mathrm{head}}
$$

只有各层形状、注意力类型与路由行为相同时，才能直接用单层耗时乘层数。例如 61 层中前 3 层稠密、后 58 层均为相同 MoE 时，层耗时为 3 倍稠密层加 58 倍 MoE 层。首尾各执行一次。IFSim 的输出头只对每条序列最后一个位置投影。

### 3.3 为什么先汇总 FLOPs 会低估时间

若算子 A 的计算和访存分别需要 8、2 μs，算子 B 分别需要 2、8 μs，串行耗时为 8+8=16 μs。若先分别合并两项，再取最大值，只得到 10 μs。这相当于假定 A 和 B 可以跨算子互相覆盖。

$$
\sum_i\max(c_i,m_i)\ \geq\ \max\left(\sum_i c_i,\sum_i m_i\right)
$$

## 4. L3 单机多卡模型分析 { #single-node }

### 4.1 先切形状，再算时间

设 s 为相邻同步点间的阶段，g 为参与该阶段的 GPU，𝒦 为该卡本地算子集合。在各卡同步开始、阶段间通信不重叠的情况下，

$$
T_{\mathrm{node}}=\sum_s\left[\max_g\left(\sum_{i\in\mathcal K_{s,g}}t_{i,g}\right)+T_{\mathrm{comm},s}\right]
$$

例如第一阶段两卡耗时 8、3 μs，第二阶段耗时 2、7 μs，阶段间有 4 μs 同步。总时间是 8+4+7=19 μs。若只在最后比较每卡总时间，就会得到 14 μs，漏掉两次等待中最慢卡发生了切换。

| 策略 | 本地工作如何变化 | 新增代价 |
| --- | --- | --- |
| TP | 按头或矩阵维度切分 | 行并行结果归约、部分 KV 复制 |
| PP | 每个阶段常驻一部分层 | 阶段间发送激活，单批仍依次经过各段 |
| DP | 完整副本独立处理请求 | 单副本时间通常不变，需有足够并发 |
| EP | 各卡常驻部分专家 | 分发与回收两次 AllToAll，热点卡拖慢同步 |

### 4.2 同一个 GEMM 如何切成四份

令 p=TP，输入、权重和输出统一宽度 w。两种方式的本地 FLOPs 都降到 2mnk/p，显存流量却不同。

$$
D_{\mathrm{column}}=w\left(mk+\frac{kn}{p}+\frac{mn}{p}\right)
$$

$$
D_{\mathrm{row}}=w\left(\frac{mk}{p}+\frac{kn}{p}+mn\right)
$$

列切分保留完整输入。行切分产生完整形状的局部部分和，通常需要归约。继续用前面的 BF16 GEMM，取 p=4。每卡输入或输出完整的一项仍为 1 MiB，权重从 32 MiB 降为 8 MiB，另一项为 0.25 MiB。每卡共 9.25 MiB，理想访存约 2.90 μs。

### 4.3 加上机内归约

令 D 为每卡待归约的逻辑消息字节数。均匀 Ring AllReduce 的 ReduceScatter 和 AllGather 各有 p−1 轮，每轮每卡发送 D/p 字节。

$$
T_{\mathrm{AR}}=2(p-1)\alpha+\frac{2(p-1)D}{pB_{\mathrm{intra}}}
$$

纯 SOL 令每轮启动时间 α=0。上例行切分输出为 1 MiB，单卡实际发送 1.5 MiB，在 450 GB/s 下需要 3.50 μs。该投影加归约约 6.39 μs（用未舍入值相加），相对单卡 10.64 μs 仅加速约 1.66 倍。

典型 TP 层的本地注意力和 FFN 各有一次输出归约。下面省略归一化与残差，或将其并入相邻块。

$$
T_l^{\mathrm{TP}}=T_{\mathrm{attn,local}}+T_{\mathrm{AR1}}+T_{\mathrm{FFN,local}}+T_{\mathrm{AR2}}
$$

一次集合通信只计一次。若框架使用 ReduceScatter 或通信融合，需要按实际执行顺序替换这些节点。[集合通信手册](kernels/collective.md) 列出了不同操作的消息口径。


## 5. L4 多机多卡模型分析 { #multi-node }

### 5.1 先确定通信组的位置

设 N 为参与同一次集合通信的机器数，G 为每台参与的 GPU 数，每卡持有 D 字节待归约数据。N 和 G 取决于进程映射，不能直接套用整个集群的规模。

假设有两台各 4 卡的机器。若每台各放一个 TP=4 的独立 DP 副本，两个归约组均是 N=1、G=4。若单个 TP=8 副本横跨两台，归约组才是 N=2、G=4。若以 PP 划分两台机器，则层内归约可以留在机内，只在跨机阶段边界传激活。

### 5.2 分层 AllReduce 的三步推导

采用机内 ReduceScatter、跨机分片 AllReduce、机内 AllGather 的顺序。假设均匀分片，同一节点的 G 个分片同时跨机传输，三步之间不重叠。

| 步骤 | 传输范围 | 每卡单向流量 | 完成后持有的数据 |
| --- | --- | --- | --- |
| ① ReduceScatter | 本机 G 张卡 | (G−1)D/G | 本机归约后的一份 D/G 分片 |
| ② AllReduce | N 台机器的对应卡 | 2(N−1)D/(NG) | 全局归约后的一份 D/G 分片 |
| ③ AllGather | 本机 G 张卡 | (G−1)D/G | 完整 D 字节结果 |

第二步的消息只有 D/G。若每张 GPU 的网络上限为 B_cap，节点可用单向总出口为 B_node，则均分时

$$
B_{\mathrm{inter}}=\min\left(B_{\mathrm{cap}},\frac{B_{\mathrm{node}}}{G}\right)
$$

在忽略启动开销时，三步的时间相加得到

$$
T_{\mathrm{AR}}=\frac{2(G-1)D}{G B_{\mathrm{intra}}}+\frac{2(N-1)D}{NG B_{\mathrm{inter}}}
$$

两段字节数相加为 2D(NG−1)/(NG)，与同规模 Ring 归约的带宽流量一致。由于两种带宽不同，时间必须分别计算。若每一步都是环形算法且考虑每轮固定延迟，还应再加 2(G−1)α_intra + 2(N−1)α_inter。

| 边界条件 | 简化结果 |
| --- | --- |
| N=1 | 跨机项消失，退化为单机 G 卡归约 |
| G=1 | 机内项消失，退化为 N 机各一卡归约 |
| N=G=1 | 没有归约通信，仍需计算本地算子 |

### 5.3 同样 8 张卡，每卡归约 32 MB

以下使用十进制 MB 和 GB，设机内单卡单向带宽 450 GB/s，单卡网络上限 50 GB/s，不计启动延迟。

| 布局 | 机内流量/卡 | 跨机流量/卡 | 机内时间 | 跨机时间 | 一次归约 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 台 × 8 卡 | 56 MB | 0 | 124.44 μs | 0 | 124.44 μs |
| 2 台 × 4 卡，每台出口 200 GB/s | 48 MB | 8 MB | 106.67 μs | 160 μs | 266.67 μs |
| 2 台 × 4 卡，每台出口 50 GB/s | 48 MB | 8 MB | 106.67 μs | 640 μs | 746.67 μs |

最后一行每卡只能分到 12.5 GB/s。三种布局的归约总字节数相同，时间却相差近 6 倍。若每层串行执行两次这样的归约，32 层模型仅这部分就分别需要约 7.96、17.07 和 47.79 ms。实际模型需要按每次消息的真实大小重算。

第三行的跨机时间可逐步复算。每卡流量为 2 × (2−1) × 32 / (2 × 4) = 8 MB，带宽为 min(50, 50/4) = 12.5 GB/s，因此跨机段需要 8 × 10⁶ / (12.5 × 10⁹) = 640 μs。这里使用十进制 MB，前面的 GEMM 例子使用二进制 MiB。

### 5.4 哪些场景要换公式

- **PP 跨机**按单向 [P2P](kernels/p2p.md) 计算。每个边界、每个方向按实际激活形状传输，不乘 AllReduce 系数。
- **EP 跨机**要按专家所在节点统计每条路由。对均衡分布，目标在本机的比例约为 1/N，其余通过网卡。分发和回收分别计时。存在热点时按最忙的出口估算。
- **共享链路**应以每个出口上所有同时传输的字节数除以对应出口带宽，再取最慢出口。若已用每卡均分带宽，就不要再次除以 G。

以上是指定算法的近似。树形通信、分块流水、多网卡亲和性、跨交换机超售都可能改变路径和有效带宽。

## 6. 统一显存公式与可行性 { #memory }

### 6.1 容量与流量是两个量

显存带宽模型中的 D 统计一段时间内累计搬运多少字节，容量模型统计同一时刻多少字节仍然存活。32 MiB 权重被连续读取 100 次，可产生 3200 MiB 的逻辑读取量，但只需保留一份 32 MiB 权重。

$$
M_g(t)=M_{W,g}+M_{\mathrm{KV},g}(t)+M_{\mathrm{act},g}(t)+M_{\mathrm{workspace},g}(t)+M_{\mathrm{reserve},g}
$$

$$
M_{\mathrm{peak},g}=\max_t M_g(t),\qquad M_{\mathrm{peak}}=\max_g M_{\mathrm{peak},g}
$$

部署可行要求每张卡在峰值时都能容纳本地数据。

$$
\forall g,\qquad M_{\mathrm{peak},g}\le M_{\mathrm{capacity},g}
$$

对于异构集群，比较各卡占用率的最大值是否超过 1，比只比较一个全局容量更可靠。若首个 PP 阶段占 83 GiB、第二个阶段占 65 GiB，两卡都是 80 GiB，虽然合计低于 160 GiB，第一张卡仍会溢出。

### 6.2 分项如何估计

| 项 | 计算方式 | 常见误差 |
| --- | --- | --- |
| 权重 | Σ 本地常驻参数量 × 对应字节数 | MoE 只算激活专家会低估容量 |
| KV Cache | 本地批量 × 本地层数 × 保留长度 × 每行字节数 | 把全部 KV 头强行按 TP 均分，忽略头复制 |
| 激活 | 同一时刻存活的输入、输出和中间张量 | 把所有层的临时输出相加会高估 |
| 工作区 | 归约、排序、通信和后端临时缓冲 | 同一缓冲复用时只计一次 |
| 预留 | 运行时额外预算 | 已显式计算的项目避免再次预留 |

对于普通 MHA/GQA，令 b 为每副本批量，L_g 为本地层数，S_keep 为缓存保留长度，h_kv,g 为本地 KV 头数，d 为头维，w_kv 为每元素字节数。

$$
M_{\mathrm{KV},g}=2bL_g S_{\mathrm{keep}}h_{\mathrm{kv},g}d w_{\mathrm{kv}}
$$

以 Qwen3‑8B、TP=2、PP=1、每副本 4 条请求为例。每条输入 512、输出 128，按每页 16 行将 639 个已写位置对齐到 640 行。36 层，8 个 KV 头均分后每卡 4 个，头维 128，BF16。

$$
2\times4\times36\times640\times4\times128\times2=188743680\ \mathrm{Byte}=180\ \mathrm{MiB}
$$

滑动窗口可将保留长度截断到窗口大小。MLA 每行改用潜在维度与 RoPE 维度之和，DSA 另加索引缓存。详见[显存预算](memory.md)。

### 6.3 反推最大批量

若在固定序列长度下，每条请求的 KV 和峰值激活分别为 k、a，固定工作区和预留计入 M_fixed，则每卡可容纳的本地批量近似为

$$
b_{\max}=\min_g\left\lfloor\frac{M_{\mathrm{capacity},g}-M_{\mathrm{fixed},g}}{k_g+a_g}\right\rfloor
$$

固定项包括权重。剩余容量为负时模型本身就装不下。若工作区随批量非线性增长，应逐个候选重新计算。v1.1 用整段 Prefill 工作区估算峰值，未单独模拟分配器和各缓冲的生命周期。


## 7. 从一次前向到请求性能 { #metrics }

令 S 为输入长度，O 为生成长度，R 为同批完成的请求数。以下统一用秒，示例与 CLI 展示用毫秒。一次 Prefill 生成首个输出 Token，此后只需 O−1 次 Decode。

### 7.1 首 Token 时间与平均解码时间

$$
\mathrm{TTFT}=T(\mathrm{Prefill},S)
$$

$$
\mathrm{TPOT}=\frac{1}{O-1}\sum_{j=1}^{O-1}T(\mathrm{Decode},S+j),\qquad O>1
$$

第 j 步的序列长度含当前输入 Token，所以普通 Decode 实际读取 S+j−1 个历史位置。若输出只有一个 Token，TPOT 无定义，IFSim 返回 null。线上服务若要统计用户感知时间，还需计入排队、分词、采样和网络开销。

### 7.2 端到端延迟与吞吐

$$
T_{\mathrm{E2E}}=\mathrm{TTFT}+(O-1)\mathrm{TPOT}
$$

$$
\mathrm{TPS}_{\mathrm{output}}=\frac{R O}{T_{\mathrm{E2E}}}
$$

当 O=1 时直接使用 TTFT 作为总时间。这里的输出吞吐包含 Prefill 耗时。单个请求进入稳定 Decode 后的生成速度约为 1/TPOT，不能用它替代全局吞吐。

### 7.3 逐步复算一批请求

设 R=8、O=4，Prefill 用时 40 ms，随后三步分别用时 5、6、7 ms。

| 指标 | 计算 | 结果 |
| --- | --- | ---: |
| TTFT | 首次前向 | 40 ms |
| TPOT | (5 + 6 + 7) / 3 | 6 ms |
| E2E | 40 + 3 × 6 | 58 ms |
| 单请求稳定生成速度 | 1 / 0.006 | 166.67 tok/s |
| 全局输出吞吐 | 8 × 4 / 0.058 | 551.72 tok/s |

v1.1 可用 `--exact-decode` 逐步计算，默认使用一个或两个中间长度近似平均 Decode。若每步耗时随长度线性变化，中点法与逐步平均一致。跨越滑窗、稀疏上限或计算瓶颈切换时，两者可能不同。连续批处理或多个流水线批次重叠时，应改用观测窗口内完成的输出 Token 数除以窗口时长。

## 8. 用统一公式搜索部署方案 { #optimization }

### 8.1 定义候选与目标

把并行度、本地批量 b、权重和 KV 精度、不同 rank 到物理节点的映射 τ 放入一个候选配置。

$$
\theta=(TP,PP,DP,EP,CP,PCP,DCP,b,Q_w,Q_{\mathrm{KV}},\tau)
$$

[上下文并行](context-parallel.md)的 DCP 复用 TP 内的 KV 副本，CP 和 PCP 各自占卡。按 IFSim 的并行约定，EP 组内的注意力副本处理独立请求。因此总卡数和全局请求数为

$$
n(\theta)=TP\cdot PP\cdot DP\cdot EP\cdot CP\cdot PCP,\qquad R(\theta)=b\cdot DP\cdot EP
$$

给定输入输出长度，若追求满足时延约束的最高吞吐，可写成

$$
\theta^*=\underset{\theta\in\Theta_{\mathrm{feasible}}}{\mathrm{argmax}}\ \frac{R(\theta)O}{\mathrm{TTFT}(\theta)+(O-1)\mathrm{TPOT}(\theta)}
$$

若目标是降低一条请求的完成时间，改为最小化 E2E。比较固定并发的策略时，还应要求 R 等于业务指定值，否则不同配置可能处理不同数目的请求。

### 8.2 可行域

$$
M_{\mathrm{peak},g}(\theta)\le M_{\mathrm{capacity},g}\quad\forall g,\qquad n(\theta)\le N_{\mathrm{GPU}}
$$

$$
\mathrm{TTFT}(\theta)\le S_{\mathrm{first}},\qquad \mathrm{TPOT}(\theta)\le S_{\mathrm{step}}
$$

S_first 与 S_step 是业务允许的两项时间上限。还需检查模型上下文、头数与 FFN 维度的切分约束、EP 专家整除、后端精度支持。O=1 时跳过 TPOT 约束。

### 8.3 用真实的 IFSim 输出选择方案

以下以 [Qwen3‑8B 示例配置](https://github.com/taishan1994/IFSim/blob/main/examples/models/qwen3-8b/config.json) 为例。使用四张 H100、BF16，输入 2048、输出 256，取本地批量 16，PP=EP=1。表中的时间和吞吐均为理论预测。

| TP | DP | 全局并发 | 峰值 GiB | TTFT ms | TPOT ms | 输出 tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 64 | 25.07 | 524.01 | 6.098 | 7880.7 |
| 2 | 2 | 32 | 13.78 | 314.24 | 3.077 | 7454.2 |
| 4 | 1 | 16 | 8.14 | 209.36 | 1.567 | 6726.3 |

若 TTFT 上限为 350 ms、TPOT 上限为 4 ms，第一行两项都超限。剩下两行中 TP=2 的总吞吐更高，TP=4 的单请求延迟更低。第二行用显示值回算约为 32 × 256 / (0.31424 + 255 × 0.003077) ≈ 7454 tok/s，舍入会产生小幅偏差。

```bash
python -m ifsim search examples/models/qwen3-8b --cards 4 --batches 16 --prompt 2048 --output 256 --max-ttft-ms 350 --max-tpot-ms 4
```

该命令还会枚举合法 PP 方案。若只比较表中的三行，用 Python 固定 PP、EP 和 batch。

```python
from ifsim import Model, Plan, predict

model = Model.from_hf("examples/models/qwen3-8b")
for tp in (1, 2, 4):
    plan = Plan(tp=tp, dp=4 // tp, batch=16)
    r = predict(model, plan, prompt=2048, output=256)
    feasible = r.fits and r.ttft_ms <= 350 and r.tpot_ms <= 4
    print(tp, plan.requests, round(r.output_tps, 1), feasible)
```

### 8.4 理论搜索和当前实现的差别

数学模型允许使用不超过预算的卡数，并联合选择精度和机器布局。v1.1 的 [search](search.md) 使用恰好指定的卡数，固定硬件与两项精度，枚举并行因子和传入的批量。比较不同预算或量化方案时要分别调用。多机布局可通过 [Topology](distributed.md) 显式指定。

## 9. 与 IFSim v1.1 的对应 { #implementation }

| 公式 | 现有实现 |
| --- | --- |
| 局部工作量与峰值速率 | [Work.on](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/hardware/core.py) |
| 算子形状和通信位置 | [blocks.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/blocks.py) |
| 静态批次串行累计、显存和吞吐 | [planner/evaluate.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/planner/evaluate.py) |

v1.1 支持最大覆盖与均匀路由、分页 KV、分层通信和逐位置 Decode。主预测仍按均衡分片和串行 PP，流水线气泡与重叠可在[场景分析](distributed.md)中比较。
