# MoE 专家负载、Grouped GEMM 与 EP 流水线

**一次 MoE 推理要区分三个量。** 所有路由专家决定常驻容量，本轮命中的专家决定权重读取，各 EP 卡上不同形状的矩阵乘决定最慢卡时间。增加微批数可以让下一批分发和上一批回收与当前计算重叠，也会增加权重重读、矩阵尾块和通信启动次数。

默认保留[旧版专家覆盖模型](moe.md)。传入 `MoEConfig` 或在 CLI 选择 `--moe-model grouped` 即启用整数路由模型。无需真实权重、路由记录或 GPU 实测数据。硬件配置决定 Tile、Wave 与分层带宽，见[硬件感知执行模型](execution.md)。

## 快速复算

```python
from ifsim import DEVICES, Model, MoEConfig, Plan, predict, sensitivity

m = Model.from_hf("examples/models/deepseek-v32")
p = Plan(ep=8, batch=1)
opts = dict(device=DEVICES["b200"], quant="fp8", kv_dtype="bf16",
            prompt=8192, output=1024, block=16, performance_model="hardware_aware",
            attention_backend="split_kv", kv_splits=4, dsa_layout="recent", dsa_fusion=16,
            moe=MoEConfig(hot_fraction=0.25, placement="striped", chunks=4, overlap=1))
r = predict(m, p, exact_decode=True, **opts)
print(r.ttft_ms, r.tpot_ms, r.output_tps)
print(r.chunk_report[0]["moe"])
print(sensitivity(m, p, "moe_chunks", [1, 2, 4, 8], **opts))
```

本例 TP=1、EP=8，每个源卡各有 1 个请求，**全局共 8 个请求**。每个请求都输入 8192、输出 1024。此前 TP=8 的单请求结果使用不同的并行方案和请求数。

| MoEConfig 字段 | CLI | 默认设置 |
| --- | --- | --- |
| `hot_fraction` | `--moe-hot-fraction` | 0，取值 0 到 1，强制路由到前 K 个专家的 token 占比 |
| `placement` | `--moe-placement` | contiguous 连续放置，另可选 striped 交错放置 |
| `chunks` | `--moe-chunks` | 1，每次 MoE 调用内部的微批数，最多取每卡 token 数 |
| `overlap` | `--moe-overlap` | 0，取值 0 到 1，仅作用于满足依赖的计算与通信 |
| `startup_us` | `--moe-startup-us` | 0，非空分发、回收各计一次启动时间，单位 μs |

可传同名字段组成的 Python 字典。`routing="uniform"` 属于旧版期望覆盖模型，不能混用于分组路径。MoE 微批在路由层内部切分，独立于 Prefill Chunk 和 DSA 查询分组。

## 1. 从输入 token 推导专家负载

设 E 为路由专家数，K 为每 token 选择的不同专家数，P 为 EP 卡数，T 为每个源卡本轮的 token 数。H 为隐藏维度，I 为单个专家的中间维度除以 TP。全组有 PT 个 token，产生 PTK 条分配。共享专家对所有本地 token 执行一次独立 FFN，不占 K。

按源卡号和本地行号给 token 编号。令 f 为热点比例，前 n 个 token 中强制命中热点的数量为

$$
F(n)=\lfloor nf+0.5\rfloor
$$

区间 [a,b) 中有 F(b)−F(a) 个热点 token，各选专家 0 到 K−1。其余 token 按循环序列依次取连续 K 个专家，起始偏移由 (a−F(a))K mod E 确定。普通路由也可能命中热点。切分微批时沿用原偏移，因此合并各微批的路由表可恢复原表。

- 连续放置时专家 e 所在卡为 floor(e/(E/P))。
- 交错放置时所在卡为 e mod P。
- 每张卡驻留 E/P 个路由专家。没有丢弃超额 token，也不复制热点专家。

用 `expert_routes` 可以在不计算整模型的情况下检查整数路由表。

```python
from ifsim import MoEConfig, expert_routes
for n, rows, flow in expert_routes(5, 8, 2, 4, MoEConfig(hot_fraction=1)):
    print(n, rows, flow)
```

此处四张卡各输入 5 个 token，每个 token 固定选择专家 0 和 1。连续放置时两位专家都在卡 0，接收行数为 [40,0,0,0]。改成交错放置后为 [20,20,0,0]。定义微批内专家行数 mₑ 和卡接收量 Rᵣ，平均值按本微批每卡 n 个 token 计算。

$$
R_r=\sum_{e\in r}m_e,\qquad L_{\mathrm{rank}}=\frac{\max_r R_r}{nK},\qquad L_{\mathrm{expert}}=\frac{E\max_e m_e}{PnK}
$$

上例卡级不均衡度从 4 降到 2，专家级不均衡度始终为 4。即使 f=0，小批量下连续的专家编号也可能集中在少数卡上。该路由情景不代表独立均匀随机抽样。

## 2. Grouped GEMM 与权重流量

每个微批在每张卡上跳过零行专家，其余专家一起发起 Gate/Up 和 Down 两次分组矩阵乘。每个专家的形状分别为 [mₑ,H] × [H,2I] 和 [mₑ,I] × [I,H]。单卡有效矩阵运算量为 6RᵣHI FLOPs。

对于任一投影 [mₑ,k] × [k,n]，定义 Tile 为 (x,y,z)。先按专家独立取整行块数，再把所有专家的 CTA 排入同一轮分组调度。

$$
U=\sum_{e:m_e>0}\left\lceil m_e/x\right\rceil,\qquad C=U\lceil n/y\rceil,\qquad F_{\mathrm{pad}}=2Cxy\lceil k/z\rceil z
$$

$$
W=\left\lceil C/(S A)\right\rceil,\qquad \eta=C/(W S A)
$$

S 为 SM 数，A 为每 SM 可驻留的 CTA 数。硬件感知路径用填充 FLOPs 除以峰值算力和末波利用率 η，结合其他资源时间选取可行 Tile。理想模式仅用逻辑工作量和 HBM。比如专家行数 [1,63]，行块长 32，实际需要 1+2=3 个行块。用平均行数 32 会少算一个。

**常驻、逻辑读取和分层读取分开统计。** 设单个专家两次投影共占 B 字节，量化后计入比例因子、零点与尾块。每卡路由专家常驻 (E/P)B，当前微批逻辑读取为活跃专家数乘 B。跨微批不假设权重常驻缓存。

单个投影有 J 个活跃专家，权重操作数 B 的单份大小为 b。按每个 M 方向行块读取一次，下式中的 ρ 为 L2 复用率。

$$
B_{\mathrm{L2}}=Ub,\qquad B_{\mathrm{HBM}}=Jb+(1-\rho)(U-J)b
$$

独立反量化模式中，GEMM 的 B 操作数使用展开后的 BF16 字节，压缩源权重另由转换算子计费。`expert_gate_up` 和 `expert_down` 可以独立指定量化覆盖项，也继承 `gate_up` 和 `down` 设置。

每张卡分别计算接收重排、分组投影、转换、激活和逆重排时间。微批计算时间取整条路径最慢的卡，各微批可以有不同的最慢卡。共享专家、Router、Top-K 和最终加权合并在此之外计费。

## 3. Token Dispatch 与 Combine

流量矩阵 F 的元素 Fᵢⱼ 表示源卡 i 分配到目的卡 j 的行数。每行和为 nK，每列和为 Rⱼ。自发自收的对角线保留计算，排除链路流量。

在机内和跨机两种链路上分别统计每卡发送量与接收量。假设收发全双工，取所有端点的发送峰值与接收峰值中较大者，得到各链路需要服务的行数。根据 TP 优先的连续卡号和 `Topology.per_node` 划分节点。没有拓扑配置时都使用设备互联带宽。

| 阶段 | 每条分配的链路字节 | 本地工作 |
| --- | ---: | --- |
| Dispatch | 2H+8 | BF16 隐藏向量、32 位专家号和源行号，另计打包 |
| 专家重排 | 0 | 每次排列读写向量与 4 字节偏移，正向和逆向各一次 |
| Combine | 2H | 按原顺序回送 BF16 专家结果，另计解包 |
| Weighted Sum | 0 | 每个隐藏元素做 K 次乘法和 K−1 次加法 |

设对应的机内、跨机峰值为 L、R，字节宽度为 b。每次非空交换采用

$$
t_{\mathrm{exchange}}=t_{\mathrm{startup}}+Lb/B_{\mathrm{link}}+Rb/B_{\mathrm{network}}
$$

带宽单位为字节每秒，启动时间需换算到秒。跨机带宽沿用 [Topology 模型](distributed.md)。EP=1 没有链路交换和网络启动，仍保留本地专家排列与计算。上述四卡例子中，卡 0 自己贡献 10 行，另接收 30 行。若每节点两卡，机内峰值为 10 行，跨节点峰值为 20 行。

## 4. 计算与通信怎样重叠

每个微批 i 遵守分发 Dᵢ、计算 Cᵢ、回收 Rᵢ 的依赖。假设一个计算引擎和一个通信引擎。通信引擎优先回收上一批，再分发下一批。同一时刻不叠加两份可用链路带宽。四个微批的执行顺序如下。

| 时段 | 计算引擎 | 通信引擎 |
| --- | --- | --- |
| 启动 | 空闲 | D₁ |
| 1 | C₁ | D₂ |
| 2 | C₂ | R₁ 后 D₃ |
| 3 | C₃ | R₂ 后 D₄ |
| 4 | C₄ | R₃ |
| 排空 | 空闲 | R₄ |

越界项取 0，可重叠份额为 α。每个时段实际隐藏时间和整个流水线耗时为

$$
h_i=\alpha\min(C_i,R_{i-1}+D_{i+1}),\qquad T=\sum_i(D_i+C_i+R_i-h_i)
$$

在同一时段内按通信时长比例分摊隐藏量。首批分发和末批回收无法隐藏，单个微批没有重叠。打包、解包、共享专家和 TP 归约仍串行计费。`--overlap` 只用于 analyze 的全局对照，`--moe-overlap` 会改变 Planner 的 TTFT、TPOT 和吞吐。

分发与回收缓冲按本微批发送及接收行数之和乘 (4H+8) 估算，多个微批最多预留双缓冲。另加最忙卡的专家激活、排列索引和峰值转换空间。各层复用工作区，常驻权重不随热点比例变化。

## 5. 8 张 B200 的整模型对照

运行 `python examples/models/deepseek-v32/moe_pipeline.py`，同目录生成 `b200-moe.csv`。配置与页首一致，按 1023 次 Decode 逐步取平均。表中权重为 Prefill 各路由层最慢卡的逻辑读取量之和，包含微批重读。通信为扣除隐藏量后仍计入 TTFT 的 EP 链路时间。

| 热点 | 放置 | 微批 | α | 卡级峰均比 | 权重 GiB | 可见通信 ms | TTFT ms | TPOT ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 连续 | 1 | 0 | 1.00 | 76.16 | 105.99 | 639.97 | 14.466 |
| 0% | 交错 | 1 | 0 | 1.00 | 76.16 | 105.99 | 639.97 | 6.434 |
| 25% | 连续 | 1 | 0 | 2.75 | 76.16 | 291.46 | 1082.62 | 14.494 |
| 25% | 连续 | 4 | 1 | 2.75 | 304.66 | 72.87 | 864.03 | 14.494 |
| 25% | 交错 | 1 | 0 | 1.00 | 76.16 | 105.99 | 639.97 | 5.771 |
| 25% | 交错 | 4 | 0 | 1.00 | 304.66 | 105.99 | 639.97 | 5.771 |
| 25% | 交错 | 4 | 0.5 | 1.00 | 304.66 | 66.24 | 600.23 | 5.771 |
| 25% | 交错 | 4 | 1 | 1.00 | 304.66 | 26.50 | 560.48 | 5.771 |
| 25% | 交错 | 8 | 1 | 1.00 | 609.31 | 13.25 | 560.86 | 5.771 |

**为何 8 个微批没有继续降低 TTFT？** 交错放置下，微批从 4 增至 8，可见通信减少约 13.25 ms，专家路径却从 146.96 ms 增至 160.59 ms。权重读取翻倍，填充与逻辑 FLOPs 之比从 1 增至 1.25。两项相抵后 TTFT 增加约 0.38 ms。这一差距不能用来判断真实内核的最优微批数。

**为何 Decode 不随微批数变化？** 本例每源卡每轮只有一个 token，实际微批数固定为 1。25% 热点时，全组 8 个 token 中 2 个固定命中专家 0 至 7，其余 6 个依次选取专家 0 至 47。连续放置时最慢卡读 32 个专家，交错放置时读 6 个。由此产生的 TPOT 差异依赖编号和合成分布。

## 6. 联合搜索与排查

```bash
ifsim search examples/models/deepseek-v32 --device b200 --cards 8 --batches 1 --prompt 256 --output 8 --quant fp8 --performance-model hardware_aware --moe-hot-fraction 0.25 --moe-placements contiguous striped --moe-chunk-counts 1 4 --moe-overlap 1 --limit 4
```

Python 使用 `search(..., moe=MoEConfig(...), moe_chunk_counts=[1,4], moe_placements=["contiguous","striped"])`。搜索会同时改变 TP、PP、DP 和 EP，比较时先确认 Requests 列。固定 Plan 的敏感性轴包括 `moe_hot_fraction`、`moe_placement`、`moe_chunks`、`moe_overlap`、`moe_startup_us`。

- `prefill_work` 和 `decode_work` 中的 `moe_assignments`、`moe_remote_assignments` 是全 EP 组累计分配数。`moe_max_imbalance`、`moe_max_expert_imbalance` 为卡级、专家级峰均比，`moe_peak_expert_rows` 为单专家峰值行数。
- `moe_resident_weight_bytes` 为各路由层每卡常驻专家权重合计，`moe_weight_bytes` 为各微批最慢卡读取，`moe_group_weight_bytes` 为全组读取。`moe_operand_b_l2_bytes` 与 `moe_operand_b_hbm_bytes` 记录分组矩阵乘的权重操作数流量。
- `moe_dispatch_ms` 和 `moe_combine_ms` 为原始通信。`moe_hidden_ms` 与 `moe_exposed_ms` 之和等于原始通信。`ops_ms` 的 dispatch 和 combine 已扣除隐藏量。`moe_expert_ms` 包含排列、转换、分组矩阵乘和激活。
- 启用 `--kernel-details` 后在 `expert_gate_up` 的 `moe` 字段逐微批核对 `rows`、`flow`、`rank_us`、`critical_rank` 和 `rank_weight_bytes`。内核的 `count` 表示相同层数。
- 静态和混合批次按本轮打包后的 token 数计价。[多 EP 持续批处理](ep-continuous.md)支持异步到达、变长输入和动态热点。真实路由相关性、容量丢弃、多副本专家、链路争用与共享专家并行尚未建模。
