# 历史流量预测与多窗口 MPC 调度

什么时候该提前启一张卡？如果下一窗才出现高峰，等到队列变长再启动可能已经来不及。如果高峰很短，切换带来的排空、权重加载和服务中断又可能抵消收益。v1.15.7 在[固定 GPU 角色池](role-pool.md)上增加模型预测控制（MPC），每轮先比较未来多个窗口的完整方案，只执行第一个动作，到下一次可决策时再按新观测重算。

**优化范围**是给定预测、有限窗口、候选角色和下述工作量模型内的全局最优序列。未来到达未知，实际缓存、通信、工具返回和排空耗时还会改变执行结果。最终是否满足 SLO，由 Planner 逐请求事件回放判定。

![相同突发流量下的 P99 与角色切换次数](mpc.svg)

## 1. 如何启用

```python
from ifsim import DEVICES, Model, MPCConfig, PDConfig, Plan, RolePool, TrafficConfig, predict

model = Model.from_hf("examples/models/qwen3.8-27b")
pool = RolePool(initial="HHH", switch_ms=2, mpc=MPCConfig(
    windows=4, season=6, alpha=0.5, risk=1, prior_qps=60))
traffic = TrafficConfig(qps=60, arrivals="burst", burst_period_ms=300,
                        warmup_ms=250, duration_ms=500, scale_interval_ms=50,
                        role_pool=pool, gpu_hourly=5, seeds=[11])
r = predict(model, Plan(batch=2), device=DEVICES["b200"], prompt=512, output=4,
            traffic=traffic, pd=PDConfig(inventory={"b200": 3}),
            target_ttft_ms=150, target_tpot_ms=80)
run = r.metrics["runs"][0]
print(run["forecast_errors"])
print(run["mpc_decisions"][0])
print(run["role_history"])
```

这个最小例子演示接口。第 6 节的完整对照另有缓存、租户与启动配置。`analyze` 的相同字段位于 `prediction.metrics.runs`，`search` 可用 `pool_policies` 同时比较基线和多个 MPC 配置。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `windows` | 4 | 规划窗口个数，单窗长度为 `scale_interval_ms` |
| `season` | 1 | 周期包含多少个窗口，1 表示只跟踪近期水平 |
| `alpha` | 0.5 | 新观测在指数平滑中的权重，范围 (0,1] |
| `prior_qps` | 0 | 第一窗以前的先验速率，不自动使用流量生成器的真实速率 |
| `risk` | 1 | 给预测均值增加多少倍误差余量 |
| `mixed_efficiency` | 0.85 | 规划时 H 对共享算力的有效利用系数 |
| `drain_ms` | 0 | 在线角色退出或切换前的预计排空时间 |
| `switch_weight` | 1 | 切换机会成本权重 |
| `backlog_weight` / `terminal_weight` | 1 / 2 | 窗口末和规划期末的积压代价权重 |

省略 `mpc` 沿用 v1.15.6。启用时保留 `forecast_ms=0`，不能与 `static` 同用。`auto` 同时枚举混合与分离，`split` 只枚举分离，`hybrid` 只枚举混合。MPC 通过成本与切换锁控制频率，替代原来的 `split_at`、`idle_ms` 阈值逻辑。

## 2. 预测时能看到哪些信息

以控制周期 Δ 毫秒分桶。第 t 个桶只统计区间 [tΔ,(t+1)Δ) 内实际到达的外部任务，包含被拒绝或限流的任务。Agent 的内部节点不会被当成新的外部流量。落在右端点的请求计入下一桶，已进入队列的请求立即贡献当前负载。切换期间继续更新预测，末尾不满一窗的样本不纳入误差。

设桶计数为 x，周期长度为 S，同相位历史水平为 m。每次关闭一个完整窗口，先结算以前对该窗作出的预测，再更新该相位与全局水平。

$$
j=t\bmod S,\qquad m_j\leftarrow \alpha x_t+(1-\alpha)m_j
$$

首次看到该相位时直接采用本次计数。下一个未见过的相位使用全局指数平滑值。没有历史时取 `prior_qps × Δ / 1000`。例如周期 300 ms，Δ=50 ms，设 S=6。连续两个周期的同相位计数分别是 4 和 8，α=0.5 时，下一周期该相位的预测为 6。

对每个提前步数 h 单独维护残差，正偏差表示低估。只使用目标窗口已结束的预测对。

$$
e_{t,h}=x_t-\hat x_{t|t-h},\qquad
\mathrm{RMSE}_h=\sqrt{\frac{1}{n_h}\sum_t e_{t,h}^2}
$$

$$
U_h=\hat x_h+k\sigma_h,\qquad
\sigma_h=\begin{cases}\mathrm{RMSE}_h&n_h>0\\\sqrt{\hat x_h}&n_h=0\end{cases}
$$

k 即 `risk`。若均值为 6、历史 RMSE 为 2、k=1.5，按 9 个请求规划。尾窗只剩一半时按 4.5 个请求的连续工作量计算。`coverage` 为观察到 x ≤ U 的比例。这个经验上界没有固定置信水平，误差包含偏差，不能将 k=2 解读为 95% 保证。

### 窗口边界的去重

从 v1.15.8 起，当前窗按比例折算后的预测上界先扣除决策时已经到达的外部任务数，再将非负余量作为新增需求。假设预计 2 个请求，边界上已经到达 1 个，控制器会按该请求的真实剩余工作量加 1 个代表请求规划。后续窗口仍采用各自的完整预测。可比较 `observed_requests`、`forecast` 和路径里的 `upper_requests`。

## 3. 从请求数推到 P/D 工作量

当前排队请求、等待 DAG 节点和运行中请求先去重，按[剩余计算时间](role-pool.md)得到初始积压。未来请求用 Planner 的代表性 `prompt`、`output` 建模，a 是隔离 Prefill 时间，b 是单步 Decode 时间。首 token 已由 Prefill 产生。

$$
W_P=Q_P+U_h a,\qquad W_D=Q_D+U_h b(O-1)
$$

这里将两段工作量同时计入窗口。对长尾请求、缓存高命中和多分支 Agent，应检查代表长度。已到达的请求优先使用 `predicted_output`，缺失时按工作负载设定的输出长度计。预测层只预测外部请求数。

每个动作表示物理组数配置。三组库存、最低一组时有 H、HH、HHH、PD、PPD、PDD 六个动作。DP 决定组内副本数，EP 已进入隔离算子定价。记 v = DP × `utilization`，窗口长度为 T，受切换影响的时间为 τ，目标角色数为 n，保留原角色的组数为 m。

$$
C_r=v[n_r(T-\tau)+m_r\tau],\qquad r\in\{P,D,H\}
$$

先扣除独立 P/D 的容量，剩下的负载按比例分享 H 容量。记 R 为扣除后两段需求之和。R=0 时两段积压均为零，否则

$$
R_i=\max(0,W_i-C_i),\quad R=R_P+R_D,\quad
Q'_i=R_i\max(0,1-\eta C_H/R)
$$

η 为 `mixed_efficiency`。上述计算只用于候选比较。执行阶段按实际混合批次、专家负载、KV 迁移、链路带宽竞争和权重加载推进。

## 4. 切换是否划算

按相同角色数量的交集保留现有组。剩余活跃组优先互转，增量组冷启动，多余组退出。权重字节 B 取一组所有 DP 副本之和，带宽取存储、聚合主机和 PCIe 的最小值，单位 GB/s。

$$
L=\frac{B}{10^6\min(BW_{storage},DP\cdot BW_{host},BW_{PCIe})}
$$

$$
T_c=T_{startup}+L,\qquad T_w=T_{drain}+T_{switch}+(1-\rho)L
$$

ρ 是 `reuse_fraction`。并行变更的预计时间取相关操作中最长者，超过本窗时，剩余切换时间和保留组一起进入下一窗。切换后至少再保持一个周期。实际执行由底层事件时钟决定何时重新开放，预测阶段未逐次回放全部 DMA。

有负载时，用基础服务时间、无可用原组的中断时间及积压清空时间估计首 token 与输出间隔。P 取 a，D 取 b。无负载的阶段延迟记为 0。

$$
D_i=d_i+T_{remaining}\,\mathbf{1}_{m_i+m_H=0}+\frac{Q'_i}{v(n_i+\eta n_H)}
$$

将提供了限制的各阶段相对超限量求和。预测使用 `target_ttft_ms` 和 `target_tpot_ms`，搜索可传 `max_ttft_ms` 和 `max_tpot_ms`。

$$
V=\sum_{h,i}\max(0,D_{h,i}/SLO_i-1)
$$

以等效 GPU 毫秒比较成本。G 为每组卡数，N 为目标在线组数，s、c、w 分别为退出、冷启动和互转组数。切换机会成本属于控制器内部评分，实际账单只按物理占用时间和工具费用统计。

$$
J_h=G\left[NT+s\min(T,T_{retire})+\lambda_s(cT_c+wT_w+sT_{drain})+
\lambda_q\frac{Q'_P+Q'_D}{v}\right]
$$

规划期末再加一次剩余工作量代价，避免把积压移到窗口外。

$$
J=\sum_h J_h+G\lambda_f\frac{Q_{P,end}+Q_{D,end}}{v}
$$

### 跨窗切换与下线计费

容量损失 τ 只计本窗部分。没有保留服务组时，延迟公式中的 T_remaining 使用切换剩余全时长。若还要等待 100 ms、当前窗口仅剩 10 ms，基础 Prefill 为 2 ms，额外排队 2 ms，预计 TTFT 为 104 ms。20 ms 的限制会判为不可行。

T_retire 是退出组自己的剩余排空时间。三个 H 转为一组 P 和一组 D 时，若两个在线组切换需 8 ms，第三组排空 1 ms，则 10 ms 窗口的占用为 2×10+1=21 组毫秒。每窗可查看 `retiring_group_ms`、`projected_card_ms`、`ramp_left_ms`，实际账单仍以回放的 `card_ms` 为准。

## 5. 全局最优的边界与复核

动态规划状态包含目标角色、P/D 积压、保留角色、剩余切换时间、锁定时间和退出组数。对每个状态遍历所有允许的下一动作，锁定期间只能保持。到达完全相同的状态时，只保留字典序最小的前缀。未来成本只依赖该状态和剩余预测序列，因此不会丢掉更优解。

$$
\min_{\rm lex}\left(V,\ J,\ \sum_h\mathbf{1}_{a_h\ne a_{h-1}}\right)
$$

优先选零违约，再比较成本，最后比较变更窗口数。无可行路径时标记 `feasible=false`，执行超限最少的路径并累计 `mpc_infeasible`。`net_gain` 等于保持不动的评分减所选评分，为负可能说明额外成本换来了更小的违约量。`hold_violation` 用于核对此类情况。

**手算案例**。三组库存，初始 H，每组一张卡，v=1，η=0.75，窗口 10 ms，未来请求数 [0,3,3]。a=2 ms，b=1 ms，每个请求需要 4 ms Decode。冷启动 8 ms，热切换 1 ms，TTFT 和间隔上限分别为 5、3 ms。

| 窗口 | 动作 | 窗末 P/D 积压（ms） | 本窗评分 |
| --- | --- | --- | ---: |
| 1 | H → PD | 0 / 0 | 20 + 8 + 1 = 29 |
| 2 | 保持 PD | 0 / 2 | 20 + 2 = 22 |
| 3 | PD → PDD | 0 / 2 | 30 + 8 + 2 = 40 |

第三窗原 D 提供 10 ms，新 D 只来得及提供 2 ms。任务量为 2+12=14 ms，因此还剩 2 ms。终端代价 2×2=4，总分 **95**。只看第一窗会保持 H。`tests/test_mpc.py` 在三种负载序列上用全部 6³ 个动作组合对照动态规划，剔除不符合锁定时间的组合后核对结果。

规划没有使用束搜索截断。库存与窗口数同时增大时，状态数最坏呈指数增长。建议先使用 3 至 4 窗，查看 `evaluated` 再扩大范围。规划层和真实请求回放的 SLO 可能不同。外层 `search` 在指定策略网格中根据回放的稳定性、达标率、P95/P99 和单位成本筛选。

## 6. 三张 B200 的回放对照

在仓库根目录运行以下任一入口。Python 示例额外列出被过滤的策略。

```bash
python examples/serving/mpc.py
ifsim search examples/models/qwen3.8-27b --device b200 --cards 3 --batches 2 --prompt 512 --output 4 --traffic examples/serving/role-traffic.json --pd examples/serving/role-pd.json --prefix-cache examples/serving/role-cache.json --pool-policies examples/serving/mpc-policies.json --objective cost --limit 10 --max-ttft-ms 150 --max-tpot-ms 80
```

Qwen3.8-27B，输入 512、输出 4，batch 2，两个租户共享 256 token 前缀。配置 60 QPS、突发周期 300 ms，种子 11。预热 250 ms、测量 500 ms，每窗 50 ms。初始 HHH，TTFT ≤150 ms、输出间隔 ≤80 ms，要求至少 80% 任务达标。P99 是任务端到端时间。

| 窗数 | k | 一步覆盖率 | P99（ms） | 在线互转组次 | 单位达标成本 ×10⁶ | 回放 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0 | 73.33% | 261.202 | 3 | 120.6018 | 未过达标率 |
| 4 | 0 | 73.33% | 90.416 | 9 | 71.6577 | 通过 |
| 4 | 1 | 93.33% | 62.803 | 21 | 71.4317 | 通过 |
| 4 | 2 | 93.33% | 55.264 | 12 | 71.0827 | 通过 |

四组的一步 RMSE 均为 3.592 个请求。增加 k 改变安全余量，不改变预测均值。只有 15 个完整的一步观测，覆盖率分别为 11/15 和 14/15。四窗 k=2 在这四个候选中单位成本最低，但也有 11 次决策在预测上界下找不到零违约路径。真实回放按实际到达和批次执行，最终通过。不要把本次排序推到未验证的流量、输出长度或其他模型上。

排查时以 `metrics.runs` 的每个种子为单位。`forecast_errors` 按提前步数给出样本量、MAE、RMSE、偏差和上界覆盖率。`mpc_decisions` 保留预测、候选评分对照、最优路径与逐窗积压。`role_history` 记录实际角色生效时刻。打开 `trace=True` 后，可将 `mpc` 与 `role_change`、`role_ready` 和请求明细对齐。

## 多次回放的比较

需要每个随机种子都满足尾延迟、有效吞吐与成本限制时，参见[多种子约束](search.md#seed-scope)。
