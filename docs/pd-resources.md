# PD 动态合批、逐层传输与预算搜索

使用历史到达量预测未来负载并比较多窗角色序列，参见[历史流量预测与多窗口 MPC 调度](mpc.md)。

在同一批 GPU 上切换 P、D 和混合实例，参见[固定库存下的弹性 PD 与混合部署](role-pool.md)。

需要在缩容时迁移运行中的 Decode 时，参见[开放流量下的弹性 PD 与 Agent 调度](open-pd.md)。

如需估算独立副本同时冷启动时的权重加载时间，参见[开放流量、弹性部署与可持续 QPS](traffic.md)。

要加入 NVMe 回读、主动复制和跨节点 PCIe 争用，参见[缓存链路仲裁与 Agent 多轮复用](cache-fabric.md)。

有多轮对话或重复系统提示时，可继续用[前缀感知路由与多级缓存](prefix-cache.md)联合搜索显存和有效吞吐。

在 [PD 基础模型](pd.md)上，本页回答三个部署问题。P 端一次接纳几个请求合适？哪些 KV 可以在整个 Prefill 完成前发送？在卡数、每小时成本和延迟目标同时受限时，哪个配置真正产出了最多达标 token？

下文使用仓库中的 Qwen3.8-27B 配置。**库存为 2 张 B200 和 3 张 H200，假设预算为每小时 11.5 个计价单位。24 组可支付的候选里，最高有效吞吐为 261.33 token/s，使用 2 张 B200 做 P、1 张 H200 做 D。** 剩余两张 H200 闲置。价格、网络参数和争用比例是场景假设，所有时间由算子模型和事件回放计算。

## 1. 从一个计划展开 P 和 D 两个池

配置 | 所属范围 | 计价方式
---|---|---
`pd.prefill_plan` | 一个 P 实例 | batch 为每个 EP 位置同时处理的提示数上限
`plan` | 一个 D 实例 | batch 为每个 EP 位置的驻留槽位上限
`prefill_instances`、`decode_instances` | 池 | 预测时固定，搜索时由候选配比给出
`dp` | 实例内 | 每个 DP 副本拥有独立计算时钟、CUDA Graph 状态、显存和收发端口
`ep` | DP 副本内 | 按位置分配请求，MoE 的 Dispatch、Grouped GEMM、Combine 按整个专家组联合计价
`source_slots` | P 端每个 EP 位置 | 尚在计算或尚未传完的请求总上限，默认 max(2, P batch)

每个实例的 GPU 数量为

$$
C=TP\times PP\times DP\times EP\times CP\times PCP
$$

DCP 使用 TP 内已有副本。总物理卡数为 P、D 两池的实例数分别乘以各自 C 后相加。DP 在事件调度时展开一次。每个副本内的 EP 共享一个计算轮次，取耗时最长的 EP 路径，只计一次组内同步。

例如 P 和 D 各有一个实例，均为 DP=2、EP=2、其余并行度为 1，总计 8 张卡。P batch=2 时，P 池可同时计算 2 × 2 × 2 = 8 个请求。只有带路由专家的模型可以设置 EP>1。下例可直接核对两侧位置和每轮 token 数。

```python
from ifsim import Model, PDConfig, Plan, predict

moe = Model(256, 4, 4, 2, 64, 512, 1024, 8192,
            experts=8, top=2, expert_dim=128, shared_dim=128)
layout = Plan(dp=2, ep=2, batch=2)
cfg = PDConfig(prefill_plan=layout, request_count=8, layerwise=True,
               dma_share=0.5, trace=True)
r = predict(moe, layout, pd=cfg, prompt=17, output=3, prefill_chunk_size=10)
print(r.cards, r.timeline[0]["ep_tokens"])  # 8, [20, 20]
print([(x["p"], x["pr"], x["d"], x["dr"]) for x in r.requests])
```

`p` 和 `d` 是池内展开后的副本编号，按实例号 × DP + 实例内副本号计算。`pr`、`dr` 是相应副本内的 EP 位置。

## 2. Prefill 如何动态合批

P 在每次 Chunk 结束时接纳已到达的请求。若某个短请求已经生成首 token、缓存仍在发送，它继续持有源槽。剩余槽位可以接纳下一条提示。请求输出长度超过 1 时，调度器还会提前预留 D 槽位，防止 P 算完后找不到接收位置。D 在每轮边界将 KV 齐备的请求加入批次。

在每个 P 端 EP 位置内，令 B 为本轮剩余 token 预算，n 为尚未分配的请求数，L 为本请求的剩余输入，C 为分块上限。按进入顺序分配

$$
q_i=\min\left(L_i,C,\left\lfloor B/n\right\rfloor\right),\quad
B\leftarrow B-q_i,\quad n\leftarrow n-1
$$

例子中 A 还剩 20 个 token，B 还剩 3 个，C 需要 7 个，P batch=2，每轮预算 12。第一轮 A 分得 6 个，B 用 3 个即可完成。若 B 只需输出一个 token，它当轮离开，下一轮由 A 和 C 合批。已经分配给 A 的份额不会在本轮末尾回填。

- 线性投影和 FFN 使用合并后的 token 数。批内不同请求的注意力保留各自历史和掩码。
- 有效页数按各条提示或生成上界分别取整，保留未传完的源缓存。工作区和峰值按每个计算轮次检查。
- `timeline` 中的 `ids` 和 `queries` 一一对应，`ep_tokens` 是各个 EP 位置的 token 总数，`metrics.max_prefill_batch` 记录单个 DP 副本实际出现的最大合批请求数。

## 3. 逐层异步发送

开启 `pipeline=True, layerwise=True`。Planner 将算子模板按真实层顺序展开，在该层计算完成时登记传输。下一层可立即开始，DMA 在启动延迟后参与带宽分配。默认 `layerwise=False` 仍按 Chunk 发送，`pipeline=False` 则在整条提示结束时发送一次。

第 c 块的起止位置为 a、b。最终提示长度为 L，窗口为 W。只对仍需驻留的区间 [max(a,L−W,0),b) 计算[源目标分片交集](kv-reshard.md)。每条流由请求 ID、块结束位置和层号共同标识。源、目标 PP 段分别按该层编号确定。

$$
V_{ic\ell}=\sum_{u,v}D_{ic\ell uv},\qquad V_i=\sum_{c,\ell}V_{ic\ell}
$$

GQA、MLA、DSA 按层发送有效行，量化 scale 随行计入。GDN 仅在提示最后一块发送该层最终状态。不同分块生成的中间递归状态不跨池传输。

### Qwen3.8-27B 的第一笔传输

用 1P + 2D、P/D batch 均为 2、4 个同时到达的请求，输入 2048、输出 16，每块 1024 个 token。采用下文预算配置的设备和链路参数。模型有 16 层全注意力和 48 层 GDN。

- 第一块从 0 ms 开始。按零起始编号，第 3 层在 3.1275 ms 提交 4,194,304 B，随后第 7、11 层分别在 6.2443、9.3611 ms 提交。整块在 49.8794 ms 完成。
- 每请求的注意力缓存为 16 × 2 × 4,194,304 = 134,217,728 B。最后一块再发送 154,927,104 B 的 GDN 状态，合计 289,144,832 B。
- 分块和逐层两种方案的总传输量均为 1,156,579,328 B。逐层发送改变了数据可用时间和启动次数。

发送方式 | HBM 竞争 | 4 请求总耗时 (ms) | 平均 TTFT (ms) | 最长输出间隔 (ms)
---|---|---:|---:|---:
按块 | 关闭 | 392.175 | 156.286 | 28.925
逐层 | 关闭 | 370.394 | 150.734 | 18.149
逐层 | 开启 | 370.465 | 150.749 | 18.199

本例的早期传输能与后续计算重叠。若每笔启动延迟较大，或多个副本同时传输，逐层发送未必更快。

## 4. DMA 和计算内核怎样共享 HBM

`dma_share=None` 沿用原有假设，传输流之间竞争 HBM，计算按孤立耗时前进。设置 0 < `dma_share` < 1 后，计算与传输共同受逐卡 HBM 上限约束。

记一张卡的带宽为 H，当前内核的 HBM 字节为 M，孤立执行时间为 t，配置比例为 α。使用同一单位换算后，内核需求和本轮允许 DMA 竞争的上限为

$$
b=\min(H,M/t),\qquad H_{DMA}=H-\min(b,(1-\alpha)H)
$$

把这个上限与共享网络、DP 收发端口和其他端点的限制一起交给[最大最小公平分配](pd.md)。若实际分给 DMA 的带宽为 x，计算在这张卡上的进度系数为

$$
s=\min(1,(H-x)/b)
$$

没有 HBM 访问时取 1。跨卡执行使用当前 PP 段中最慢的受影响端点。未用完的 DMA 配额自动留给计算。每过一段真实时间 Δt，内核完成 sΔt 的孤立工作，新增等待为 (1−s)Δt。新流开始、传输结束、内核切换、层结束和请求到达都会触发重新计算。

例如 H=1000 GB/s，内核需要 900 GB/s，α=0.4。DMA 上限为 400 GB/s。若实际只传 80 GB/s，计算仍以全速前进。若 DMA 使用了 400 GB/s，计算只获得 600 GB/s，进度为 2/3。

开启 `trace=True` 后，可以核对以下字段。

字段 | 解释
---|---
`send.layer`、`send.end_token` | 提交传输的层号和块结束位置
`network.ids`、`end_tokens`、`layers`、`rates_gbs` | 对齐后按每一段速率乘以时长，复原各流字节数
`network.hbm` | 同卡竞争时的内核名、物理带宽、DMA 带宽、实际计算带宽及进度系数
`isolated_ms`、`hbm_stall_ms` | 单个计算轮次的孤立时间和新增等待，两者之和为实际持续时间
`metrics.prefill_stalls_ms`、`decode_stalls_ms` | 按算子名累计的额外等待
`metrics.hbm_stall_ms` | 所有副本等待之和，多个副本可同时等待，不能直接加到集群总耗时上

## 5. 跨池请求路由

候选路径由 P 副本、P 的 EP 位置、D 副本和 D 的 EP 位置组成。先排除槽位不足或当前无法接纳新提示的位置，再按 `route_policy` 选择。

策略 | 选择规则
---|---
`least_loaded` | 优先选择活跃提示少、保留缓存少的 P 和驻留请求少的 D
`round_robin` | 按入场编号轮转两池位置，位置不可用时按轮转距离选择
`earliest_finish` | 用理论单请求耗时、剩余工作和收发积压估算最早完成的路径

预计完成时间采用相对当前时刻的近似

$$
\widehat T=\max(Q_P+P_i+X_{pd},Q_D)+D_i
$$

P 的积压按各请求未处理的提示比例估算。D 的积压按剩余输出步数乘以单步理论耗时估算。传输项包含新请求字节和相关端点已在传输的剩余字节，带宽取共享网络和收发上限的最小值。提供 `Request.predicted_output` 时优先用预测长度，否则使用输入轨迹的输出长度。最终 SLO 由事件回放判定。此策略用于入场选路，不会在生成途中重新迁移请求。

## 6. 固定库存、成本与有效吞吐

`inventory` 按设备型号声明可用卡数。P、D 使用相同设备时共同扣减同一份库存。`cards` 为总卡数，默认恰好用完，`allow_unused=True` 时可以闲置部分卡。两池每卡小时价格分别为 p 和 d，实际使用卡数分别为 Nₚ 和 Nᴅ。先过滤超过每小时总预算的候选。

$$
C_{hour}=N_P p+N_D d\le C_{budget}
$$

计时范围从首个请求到达到最后一个请求完成，包含排队、启动和排空。若第 i 个请求的首 token 及每次输出间隔均满足目标，则记为合格。只有一个输出 token 时只检查 TTFT。

$$
G=\frac{\sum_i O_i[TTFT_i\le L_F][\max_j g_{ij}\le L_D]}{T_{seconds}}
$$

- `objective="throughput"` 要求所有请求达标，再按原始输出吞吐排序。
- `objective="goodput"` 允许部分请求超时，违约请求的全部输出不计入分子，耗费的时间照计。剔除有效吞吐为零的方案。相同有效吞吐时优先选择小时成本低、用卡少的方案。
- `metrics.good_tokens` 是合格输出 token 数，`goodput_tps` 为 G。每百万合格 token 成本等于小时成本乘 10⁶ 再除以 3600G。没有合格 token 时该成本无定义。

### 预算算例

[配置](https://github.com/taishan1994/IFSim/blob/main/examples/serving/pd-budget.json) · [复现脚本](https://github.com/taishan1994/IFSim/blob/main/examples/serving/pd_budget.py) · [24 组结果](https://github.com/taishan1994/IFSim/blob/main/examples/serving/pd-budget.csv)

8 个同时到达的请求，输入 2048，输出 16，BF16，分块 1024。P 为 B200，假设每卡每小时 4 个计价单位，D 为 H200，每卡每小时 2.5 个单位。库存分别为 2 和 3 张。共享带宽 50 GB/s，单副本收发上限各 40 GB/s，单对端启动 2 μs。D batch=4，P batch 枚举 1 和 2。TTFT ≤ 350 ms，所有输出间隔 ≤ 30 ms。

配比 | P batch | 小时成本 | 最长 TTFT (ms) | 超时请求 | 原始 token/s | 有效 token/s
---|---:|---:|---:|---:|---:|---:
2P + 1D | 1 | 10.5 | 320.60 | 0 | 261.33 | 261.33
2P + 1D | 2 | 10.5 | 367.22 | 4 | 239.95 | 119.98
1P + 2D | 2 | 9.0 | 402.00 | 2 | 226.25 | 169.69
1P + 3D | 1 | 11.5 | 403.37 | 2 | 224.74 | 168.56

表中取 `least_loaded`。2P + 2D 每小时需要 13 个单位，超出预算。最优可行配比 2P + 1D、P batch=1 时，三种路由并列，128 个输出 token 全部达标，最长输出间隔为 15.15 ms，每百万合格 token 成本约 11.16 个单位。将 P batch 提高到 2 后，首 token 变慢，只有 64 个输出 token 计入有效吞吐。

```bash
python examples/serving/pd_budget.py
python -m ifsim search examples/models/qwen3.8-27b --pd examples/serving/pd-budget.json --device h200 --cards 5 --batches 4 --pd-routings least_loaded earliest_finish round_robin --prompt 2048 --output 16 --prefill-chunk-size 1024 --max-ttft-ms 350 --pd-prefill-batches 1 2 --max-tpot-ms 30 --objective goodput
```

Python 用 `pd_prefill_plans` 枚举 P 端完整 Plan，CLI 也可用 `--pd-prefill-plans` 传入各布局的 JSON 文件。D 端沿用 `tp_sizes`、`pp_sizes`、`dp_sizes`、`ep_sizes`、`cp_sizes`、`pcp_sizes` 和 `dcp_sizes`。`pd_routings` 与 `pd_concurrencies` 分别枚举路由和闭环客户端数。

## 7. 理论边界

- 每层的提交点是该层执行完成，尚未提前到 KV 投影刚完成的时刻。基础 PD 模型未模拟有限 DMA 队列、重传或跨精度转换。
- HBM 需求使用内核平均字节速率。多 EP 下采用组内关键执行路径，按当前 PP 段映射到参与传输的端点。不同卡在同一层内部的指令级差异没有单独展开。
- 实例卡型和两端价格由用户指定。成本只按配置使用的 GPU 卡时计算，不含闲置库存、网络或电费。搜索结果是给定工作负载和候选集合内的最优值，不能直接当作真实集群测量结果。
