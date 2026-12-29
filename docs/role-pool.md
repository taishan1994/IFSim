# 固定 GPU 库存下的弹性 PD 与混合部署

使用历史到达量预测未来负载并比较多窗角色序列，参见[历史流量预测与多窗口 MPC 调度](mpc.md)。

同一批 GPU 可以在长输入涌入时增加 Prefill 组，在输出积压时增加 Decode 组，低负载时由混合组直接完成两段推理。缩掉一组能省多少，取决于下一次高峰前能否及时装回权重。下面的三卡算例中，一次缩容后重新加载了 **107.58 GB** 权重，导致纯响应式策略未通过稳定性检查。

![GPU 角色切换时间线](role-pool.svg)

## 1. 一张卡只记一次

在[开放流量 PD](open-pd.md)入口传入 `TrafficConfig(role_pool=RolePool(...))`。`initial` 每个字符表示一个物理组，位置是固定组号。P 接受 Prefill，D 保留 Decode 槽位，H 在本地执行两个阶段，`-` 表示离线。历史里的 `*` 表示正在切换，不能作为初始配置。

$$
G_{\rm group}=TP\cdot PP\cdot DP\cdot EP\cdot CP\cdot PCP,\qquad
G_{\rm stock}=|\mathrm{initial}|\cdot G_{\rm group}
$$

沿用 `Plan.cards`，DCP 复用已有卡。例子 `PDH-` 配 DP=2、EP=2，其余为 1，需要 16 张卡，初始计费 12 张。EP 大于 1 需要路由专家模型。每组有 DP 个独立计算时钟，每个时钟把所有 EP rank 的本地请求交给同一次 [MoE 计算](moe-pipeline.md)，按实际专家路由定价。DP 组内所有副本完成加载后统一开放。

| 模式 | 控制方式 |
| --- | --- |
| `static` | 固定初始布局，允许 P、D 和 H 共存 |
| `hybrid` | 活跃组都转为 H，按负载增减数量 |
| `split` | 至少保留两个活跃组，动态调整 P 与 D 数量 |
| `auto` | 活跃组数达到 `max(2, split_at)` 时分离，低于门槛切到混合 |

初始状态至少有一个 H 或一对 P/D，且已满足 `min_active`。初始在线组按已加载计。两侧使用同型号、同拓扑、同 Plan、同执行配置和单价。默认 Prefill Plan 继承目标 Plan。保留 PDConfig 两个实例数的默认值 1，不同时使用 `pd_scaling`。单独设置的 P/D 卡数上限按整池可切换容量检查。

## 2. 如何预测下一段负载

每隔 Δ = `scale_interval_ms` 重新评估一次。对当前排队、等待和执行中的请求去重。用 Planner 隔离执行各个 Prefill chunk 得到总时间 a，用一个 Decode token 得到 b。输入长度 L，已有历史 h，输出估计 O 优先取 `predicted_output`，未指定则使用工作负载设定值，已生成 g 个 token。

$$
W_P=\sum_{j\in\mathrm{unfinished\ prompts}}a_j(1-h_j/L_j),\qquad
W_D=\sum_j b_j\max(0,O_j-\max(1,g_j))
$$

首 token 在 Prefill 末尾产生。上式只决定调度，实际延迟仍按每轮合批、缓存命中、DMA 和等待事件计算。

`forecast_ms` 指定前视窗 F，末尾截到流量终点。F=0 只响应现有负载。常规和泊松到达按配置均值 λ 预测。周期突发中，高峰占比 f，倍率 m，基准到达率为

$$
\lambda_l=\frac{\lambda}{1+f(m-1)},\quad
\lambda_h=m\lambda_l,\quad
\widehat N=\frac{1}{1000}\int_t^{t+F}\lambda(u)\,du
$$

以 1000 QPS、周期 10 ms、f=0.2、m=6 为例，低谷 500 QPS，高峰 3000 QPS。9 至 11 ms 跨过峰值起点，预期新增 3.5 个请求。控制器只积分已声明的周期曲线，不读未来到达样本。预测长度使用 Planner 的 `prompt/output` 代表值，多租户长尾或 Agent 多分支场景应自行设置有代表性的值。实际到达的节点使用各自长度。

$$
E=\widehat N\min(1,\Delta/F),\quad
P=W_P+Ea_0,\quad D=W_D+Eb_0(O_0-1)
$$

F=0 时令 E=0。目标利用率 u 默认 0.8。用 DP 副本数折算一个周期可用的计算毫秒，EP 的影响已包含在隔离定价中。

$$
n=\min\left(N,\max\left(n_{\min},\left\lceil\frac{P+D}{DP\cdot u\cdot\Delta}\right\rceil\right)\right)
$$

低于现有组数持续 `idle_ms` 才缩容。分离模式枚举 P 组数 k，D 组数为 n−k。平局优先保留当前比例。

$$
k^*=\arg\min_{1\le k<n}\max\left(\frac{P}{k},\frac{D}{n-k}\right)
$$

例如 4 组、P=90 ms、D=30 ms，三种比例的瓶颈分别为 90、45、30 ms，选择 3P+1D。分配时优先保留原角色中的忙组。任何组仍在转换时不再改计划，完成后至少保持一个周期。观测窗结束后只排空和完成在途转换。

## 3. 一次切换的开销

1. **停止接单**。受影响组退出路由集合。旧请求仍能执行。D 可以在 token 边界迁到保留的 D，目标相同 EP rank 必须有可用槽位。复制期间两端占槽，完成后释放源端。没有目标、关闭 `migrate` 或 H 持有本地 KV 时在原组排空。
2. **重分布 KV**。活动迁移长度为 `min(window, prompt + generated - 1)`。由 [KV 重分片](kv-reshard.md) 计算各物理端点字节，包括适用的状态与量化元数据。等待在途复制、回写和固定块释放。P 与 H 间保留本地前缀。转 D 或下线时尝试将可复制 HBM 块交给剩余的 P/H 站点，容量不足的可重算块允许丢弃。`warm_blocks` 限制上线后每个 DP 副本异步预热的块数。
3. **切换与装载**。清除旧图和私有池状态。在线互转收取 `switch_ms`，离线启动收取 `startup_ms` 并全量加载。第 i 个副本各卡权重求和为 B，复用率 ρ 默认 1，冷启动时为 0。

$$
B_{\rm load,i}=\lceil B_i(1-\rho)\rceil,\qquad
T_{\rm group}=T_{\rm drain}+T_{\rm setup}+\max_i T_{\rm load,i}
$$

加载与 KV 搬运按[链路与 HBM 仲裁](cache-fabric.md)推进，共享存储、主机、PCIe、GPU 带宽限制会改变完成时刻。组内按最慢副本上线。`switch_group_ms` 累加在线互转耗时，并行切换会重叠。

## 4. H 如何合批

P→D 走跨组传输，H 只接本 worker 同一 EP rank 的本地请求。每个 rank 对 Prefill 和 Decode 预留的请求去重后检查 batch 和租户保留槽。先给可执行的 Decode 各分配 1 个 token，再将剩余预算按剩余 prompt 数依次均分，并限制单次 chunk 长度。

$$
Q_{\rm round}=N_{\rm decode}+\sum_j q_j\le \mathrm{max\_num\_batched\_tokens}
$$

例如预算 16，已有两个 Decode，两个新请求分别剩 5 和 20 token，chunk 上限 8。第一个取 min(5,7,8)=5，第二个取 min(20,9,8)=8。该 rank 用 15 token 执行一轮，投影和 FFN 按合批规模定价，注意力保留各自历史。H 共用一个计算时钟和物理 HBM 端点，省去 P→D 传输，长 prompt 仍可能拉长已有请求的输出间隔。

## 5. 固定库存下搜索成本

按整个运行轨迹累加卡毫秒，包括预热窗口、排队、转换和尾部排空。离线卡只占库存。设每卡每小时价格为 c，A 为在线及切换组数，达标任务数为 M。

$$
C_{\rm good}=\frac{\sum_s\left[cG_{\rm group}\int A_s(t)\,dt/3600000+C_{\rm tool,s}\right]}{\sum_s M_s}
$$

`budget_per_hour` 按满库存检查，单位成本按实际占用计算。达标成本覆盖全部种子的完整回放，`good_qps` 统计测量窗内完成且达标的任务。搜索先逐种子检查稳定性、达标率和损失，再过滤任务 P95/P99、成本和命中率。`objective="cost"` 在所有通过的候选中最小化单位达标成本。要找最大可持续目标到达率，改用 `sustainable_qps` 并提供 `qps_values`。这是有限策略网格上的最优，未穷举每个时刻的全部动作序列。

```python
from ifsim import DEVICES, Model, PDConfig, Plan, RolePool, TrafficConfig, predict

model = Model.from_hf("examples/models/qwen3.8-27b")
traffic = TrafficConfig(qps=60, duration_ms=500, warmup_ms=250,
                        scale_interval_ms=50, idle_ms=100, gpu_hourly=5,
                        role_pool=RolePool(initial="HHH", switch_ms=2, forecast_ms=50))
r = predict(model, Plan(batch=2), device=DEVICES["b200"], prompt=512, output=4,
            traffic=traffic, pd=PDConfig(inventory={"b200": 3}))
print(r.metrics["runs"][0]["role_history"])
```

`search` 支持 `pool_policies`、`dp_sizes`、`ep_sizes`、批量、分块、路由和缓存候选。不同并行度需要相应调整初始串长度以匹配总卡数。完整对照使用仓库根目录下的以下命令，两种入口任选其一。

```bash
python examples/serving/role_pool.py
ifsim search examples/models/qwen3.8-27b --device b200 --cards 3 --batches 2 --prompt 512 --output 4 --traffic examples/serving/role-traffic.json --pd examples/serving/role-pd.json --prefix-cache examples/serving/role-cache.json --pool-policies examples/serving/role-policies.json --objective cost --limit 10
```

## 6. Qwen3.8-27B 三张 B200 回放

输入 512、输出 4、batch 2，两个租户共享 256 token 前缀，目标 60 QPS，突发周期 300 ms，种子 11，预热 250 ms、测量 500 ms，每卡每小时价格假设为 5。缩容等待 100 ms，控制周期 50 ms。以下为纯理论短窗结果，样本不足以推断生产环境的稳定容量。

| 初始与策略 | 有效任务/s | 任务 P99 (ms) | 单位达标成本 × 10⁶ |
| --- | ---: | ---: | ---: |
| HHH 固定 | 56 | 53.183 | 71.0827 |
| PDD 固定 | 56 | 120.676 | 71.4317 |
| HHH 自动，前视 50 ms | 56 | 120.676 | 71.4317 |
| PPD 固定 | 56 | 246.753 | 73.0145 |

自动前视策略在起点转成 PDD，复用 161,375,990,784 字节权重。相同初态关闭预测后，250 ms 开始缩容，252 ms 只剩一个 H。350 ms 再扩容，两组全量重载，在约 2036 ms 才全部就绪，触发积压增长、损失和达标率检查。该候选未进入上表。短输出下本地 KV 很有优势，不能把这组排序直接用于长输出。

排查时先读 `metrics.runs` 内的 `role_history`、`peak_cards`、`card_ms` 和 `mixed_rounds`。再查 `load_bytes`、`reused_bytes`、`migrate_bytes`、`handoff_bytes` 和 `warm_bytes`。启用 `trace=True` 后，按 seed 和时间对齐 `role_change`、`role_ready`、`move_decode`、`move_complete`、`mixed` 及实际 token 间隔。切换时间、复用率、价格与预测曲线均为场景参数，未使用 GPU 实测。
