# 异构 KV 重分片与分布式 DSA

对尚未确定能命中多少历史的请求，可通过 [Radix Tree](prefix-cache.md) 回放，从已完成的块计算可复用长度。

按流水段逐层发送和传输字节守恒的例子见[PD 逐层传输](pd-resources.md)。

若源池也需要执行 Prefill，或要模拟异构 GPU、分块传输和多请求争用，参阅[异构 PD 分离](pd.md)。

已有 4096 个 token 的缓存放在 24 张 B200 上，接下来用另一组 16 张 B200 处理剩余 256 个输入 token、生成 16 个 token。要回答首 token 需要多久，先确定缓存从哪张卡发到哪张卡，再确定每个查询实际访问哪些本地行。

在下文的 DeepSeek-V3.2 算例里，**缓存导入占 1.7902 ms，8 行流式融合的 TTFT 为 53.3206 ms，平均 TPOT 为 2.3934 ms**。全部结果由公开配置和显式场景假设计算，没有使用 GPU 实测延迟。

## 1. 从并行布局推导源卡与目标卡

变量 | 含义
---|---
TP、PP | 每层的张量分片数、按层划分的流水段数
DP、EP | 副本数和专家组内位置数，每个位置处理自己的请求
CP、PCP | 跨阶段上下文组、Prefill 查询分组
DCP | 从 TP 内拥有同一 KV 的副本中划分 Decode 位置
K | 缓存位置分片数，等于 CP × DCP

物理卡数等于 TP × PP × DP × EP × CP × PCP。DCP 复用 TP 内的卡。对原始位置 i，卡上对应的缓存行号为 floor(i/K)，所有者是 i mod K。在一个 TP 和上下文组中，令 t 为 TP 编号，c 为上下文卡编号。该卡存储的余数为

$$
r=(c\bmod CP)+CP\,(t\bmod DCP)
$$

PCP 复制持久缓存。GQA 按连续 KV 头分配，TP 超过 KV 头数时复制相同的头。MLA 每个 TP 成员共享压缩表示。DCP 必须整除可用副本数。PP 根据层编号在两边分别定位，前面的段优先接收不能均分的层。

### 1.1 非整倍数的分片变换

已缓存 C 个 token，滑窗长度为 W，保留区间 [A,C)，其中 A=max(0,C−W)，无滑窗时 A=0。源和目标位置分片数分别为 S 和 D。源分片 u 向目标分片 v 发送的行数为

$$
N_{uv}=\sum_{i=A}^{C-1}[i\bmod S=u]\,[i\bmod D=v]
$$

实现只枚举一个最小公倍数周期。每个起点 i 代表 1+floor((C−1−i)/lcm(S,D)) 行。即使起点不为零，总行数仍等于 C−A。

例如两层 GQA，每层 2 个 KV 头、头维度 16，BF16。源 TP=2、CP=3，目标 TP=4、CP=2、DCP=2。17 个位置按 3 → 4 分片，每个头的路由如下。

源余数 | 目标 0 | 目标 1 | 目标 2 | 目标 3 | 行数
---|---:|---:|---:|---:|---:
0 | 2 | 1 | 1 | 2 | 6
1 | 2 | 2 | 1 | 1 | 6
2 | 1 | 1 | 2 | 1 | 5
合计 | 5 | 4 | 4 | 4 | 17

每头每行跨两层占 2 × 2 × 16 × 2 = 128 B。总量为 17 × 2 × 128 = 4352 B，最忙源卡发 768 B，最忙目标卡收 640 B。按总字节除以卡数会低估两边的峰值。

### 1.2 从逻辑字节到实际传输

- GQA 为每个 KV 头分别发送 K 和 V。MLA 发送 latent 和 RoPE，DSA 另含索引向量。INT8 或 FP8 分组量化时，每个分组含一个 FP16 scale，latent 与 RoPE 合为一组向量计数，索引单独取整。
- 每份目标物理副本都要收到数据。若有多个等价源，按已发送字节最少、卡号最小的顺序选择。每条流合并同一源卡和目标卡之间的多个头、层和位置。该贪心策略不保证全局最优。
- GDN 的 FP32 递归状态和 BF16 卷积历史只按 TP 切分，按目标 CP × PCP 复制。每层字节为 4 × Hᵥ × dₖ × dᵥ + 2 × 卷积核宽度 × (2Hₖdₖ + Hᵥdᵥ)，与缓存长度无关。
- 分页表由目标端重建，每个含注意力层的目标流水段每卡每请求预留 ceil((C−A)/(D × block)) 个表项。链路只传有效行，尾页空位不传。

### 1.3 迁移时间

T 和 R 表示各卡发送、接收字节，P 表示页表写入字节。按节点汇总同方向流量得到最大值 V，端点最大流量记为 M。带宽统一使用 B/s，单个对端启动延迟 α 使用秒，d 为最忙端点的不同对端数。

$$
t_{link}=\max\left(\frac{M}{B_{gpu}},\frac{V}{B_{node}}\right)
$$

$$
t_{move}=\frac{\max_i T_i}{B_{HBM}}+t_{link}+\frac{\max_j(R_j+P_j)}{B_{HBM}}+d\alpha
$$

给出拓扑时，两池按独立节点对齐，取 GPU 与节点带宽瓶颈。省略拓扑时，链路时间用 M 除以设备链路带宽。读、传输、写和启动串行计价。返回时间单位为 ms。`execution.reshard.flows` 可查逐卡字节，目标卡号从 `target_offset` 起算。

## 2. 从全局 Top-K 到每卡局部并集

1. 各卡给可见索引打分，每个查询在每卡最多提交 min(TopK, ceil(可见长度/分片数)) 项。分数和 ID 合计 8 B。先交换候选再归并出全局 Top-K，避免把每卡 Top-K 都当作有效 KV。
2. 已排序输入用 `presorted`。需要排序时，在全局选择后计入 `index_sort`。Bitonic 补齐到二次幂，Radix 对 32 位 ID 做四轮 8 位排序。未超出 Top-K 的全可见行无需额外排序。
3. Prefill 先在 DCP 组恢复历史，再用 CP 个位置所有者。PCP 的相邻本地查询在全局相距 PCP 个位置。Decode 用 CP × DCP 个所有者，每次只有一行查询，当前 token 保留在片上。
4. 令查询 q 选中的全局位置集合为 I。对所有者 r，将每个全局半开区间 [a,b) 映射为 [ceil((a−r)/K),ceil((b−r)/K))，合并相邻本地范围。这里 K 使用当前阶段的位置所有者数。

$$
L_{qr}=\{\lfloor i/K\rfloor\mid i\in I_q,\ i\bmod K=r\}
$$

同卡同请求的 F 行查询组成一组 G。每组只加载一次局部并集，使用逐行掩码保留原始因果约束。每头节省的行数为

$$
U_{Gr}=\bigcup_{q\in G} L_{qr},\qquad
S_{Gr}=\sum_{q\in G}|L_{qr}|-|U_{Gr}|
$$

例如 r=0、K=2，两行分别选中 {4,5,6,7} 和 {6,7,8,9}。偶数卡上的本地列表为 {2,3} 和 {3,4}，并集有 3 行，节省 1 行。奇数卡独立得到同样的结果。不同卡之间没有共享读取。

### 2.1 融合成本

模式 | 列表归并 | 额外开销
---|---|---
`basic` | 按头估计归并操作 | 简化模型，不单列同步
`streaming` | 各头在注意力核内归并 | 共享内存、掩码测试、屏障
`materialized` | 独立的 `dsa_union` 为多头生成一次列表 | 全局工作区、读写、掩码和屏障

物化缓冲区每请求包含 4 × 并集行数之和、每组 ceil(实际查询行数 × 并集大小 / 8) 字节掩码，以及 4 × (组数 + 1) 字节偏移。按 KV Tile 宽度 B 补齐后，每头每组需要计算 F × B × ceil(|U|/B) 对位置，尾组也按 F 行执行。因此读取减少时，矩阵计算仍可能增加。

### 2.2 随机访存与同步

连续段按本地地址计数，Decode 还需在页和 Split-KV 分界处切开。设一行宽度为 w 字节，事务粒度为 A 字节，连续段为 [l,h)，基址对齐，实际传输字节为

$$
B_{segment}=A\left(\left\lceil\frac{hw}{A}\right\rceil-\left\lfloor\frac{lw}{A}\right\rfloor\right)
$$

减去 (h−l)w 即为额外读取。L2 按全部访问统计，HBM 保留必需流量，并按 `1−l2_reuse` 计入重复流量。Prefill 使用重建后的 BF16 K/V 行宽，Decode 使用含 scale 的压缩行宽。事务参数为 0 时不加对齐开销。

若连续段数为 N，可并行发出的段数为 P，单波延迟为 λ ns，则以微秒计的内核时间为

$$
t_{kernel}=\max\left(t_{roofline},\left\lceil\frac{N}{P}\right\rceil\frac{\lambda}{1000}\right)+t_{barrier}
$$

访存等待与带宽下界取最大值。屏障额外相加，物化时由独立列表内核承担。每张卡先合计本地建表和注意力时间，再选最慢的完整路径。每条 PCP 查询条带独立求值，按理论耗时选取关键条带。随后进行局部 Split-KV 归并和[分布式 Softmax](sharded-kv.md)。

`recent`、`sink_recent`、`striped`、`compact` 使用可枚举的合成位置。`scattered` 在稀疏区按均衡行数、每行独立一段估计，缺少具体 ID 时仅允许 F=1。未配置 DSA 扩展参数时沿用原有分片基线。

## 3. 在 Planner 中复现

[Python 示例](https://github.com/taishan1994/IFSim/blob/main/examples/distributed/reshard_sparse.py) · [源布局](https://github.com/taishan1994/IFSim/blob/main/examples/distributed/kv-source.json) · [完整 CSV](https://github.com/taishan1994/IFSim/blob/main/examples/distributed/b200-reshard-sparse.csv)

源池 TP=4、PP=2、CP=3，目标池 TP=2、EP=2、CP=2、PCP=2、DCP=2。batch=1 表示每个 EP 位置 1 个请求，合计 2 个请求。INT4 用于权重，缓存为 BF16。假设每个对端启动 2 μs，单波随机访存 100 ns，并发 32 段，事务 256 B，屏障 20 ns。以下命令在仓库根目录执行。

```bash
python examples/distributed/reshard_sparse.py
python -m ifsim search examples/models/deepseek-v32 --device b200 --system-topology node --cards 16 --tp-sizes 2 --pp-sizes 1 --dp-sizes 1 --ep-sizes 2 --cp-sizes 2 --pcp-sizes 2 --dcp-sizes 2 --batches 1 --prompt 4352 --output 16 --quant int4 --block 16 --kv-sources examples/distributed/kv-source.json --cached-tokens 4096 --reshard-startup-us 2 --attention-backend split_kv --kv-splits 2 --dsa-layout striped --dsa-fusion-sizes 1 4 8 --dsa-fusion-modes streaming materialized --dsa-sort radix --dsa-transaction-bytes 256 --dsa-gather-latency-ns 100 --dsa-gather-parallelism 32 --dsa-barrier-ns 20 --json --limit 6
```

总传输量 1,407,188,992 B，最忙卡发 59,623,168 B、收 87,949,312 B，重建页表共 4096 B。源读 0.00774 ms，链路 1.75899 ms，目标写 0.01142 ms，启动 0.012 ms。相加得到 1.79015 ms。

流式融合行数 | 读取行数 | 连续段数 | 访存延迟下界之和 (ms) | TTFT (ms) | TPOT (ms)
---:|---:|---:|---:|---:|---:
1 | 511,705,088 | 1,998,848 | 6.2464 | 58.7447 | 2.3934
4 | 128,675,840 | 499,712 | 1.5616 | 54.1014 | 2.3934
8 | 64,837,632 | 249,856 | 0.7808 | 53.3206 | 2.3934

表内读取行数和段数来自 `prefill_work`，按关键卡、头和层累计。迁移总量则覆盖两池间全部流。8 行融合节约了 446,867,456 次行读取，TTFT 降低约 9.23%。Decode 每请求每步只有一个新查询，因此本例 TPOT 不变。切换到物化模式后关键卡可能改变，读取行数也会略有差异。

### 3.1 接口和边界

- 只看迁移时调用 `reshard_kv(model, source, target, tokens)`。可传 `routes=[(源组, 目标组, 请求数)]`，组号为 DP 编号 × EP 度数 + EP 编号。默认按目标组号对源组数取余，源 Plan 的 batch 不决定请求数。
- 固定布局用 `predict(..., kv_source=source, cached_tokens=4096)` 或 CLI 的 `--kv-source`。只设 `cached_tokens` 时沿用本地已命中语义。每个请求有等长私有前缀，至少还要有一个输入 token，不与共享 `prefix` 叠加。
- `search(..., kv_sources=[source1, source2], ...)` 支持与目标并行度、Split-KV、融合行数、融合模式及 TTFT/TPOT 约束联搜。源布局固定和枚举二选一。用 `sensitivity` 对启动延迟、Gather 延迟或并发度做假设对比。通过 `kernel_details=True` 查看 `owner_us`、`owner` 和 `pcp_rank`。
- 静态预测仅首个 Chunk 计入 `kv_reshard`。连续批处理在请求入场轮计价，抢占后若从头重建则再次导入。查 `timeline[].reshard` 和 `metrics.reshard`。后者的 ms 累加各事件，多个副本同时导入时不能直接当作墙钟时间。混合轮同步导入会让同轮 Decode 等待。
- 两池使用相同模型、设备规格和缓存精度。源缓存已驻留，算例不含生成此前 4096 个 token 缓存的时间。卡数预算和显存可行性只检查目标池。当前假设同步直传，不模拟跨池并发事件的链路争用、传输压缩或跨精度转换。运行中的[自动负载均衡](dp-migration.md)仍在同构池内完成。
