# 开放流量下的弹性 PD 与 Agent 调度

使用历史到达量预测未来负载并比较多窗角色序列，参见[历史流量预测与多窗口 MPC 调度](mpc.md)。

在同一批 GPU 上切换 P、D 和混合实例，参见[固定库存下的弹性 PD 与混合部署](role-pool.md)。

v1.15.5 将 [开放流量](traffic.md)、[PD 分离](pd-resources.md)、[分层缓存](cache-fabric.md) 和 [Agent DAG](agent-dag.md) 接入同一个事件时钟。三张 B200 的示例中，1P＋2D 可以在 80 QPS 通过队列与请求达标检查，但任务 P99 为 169.78 ms。加上 P99 ≤ 150 ms 等约束后，候选中最大可持续目标到达率降为 **60 QPS**。

![开放流量、Agent 工作流、P/D 池和数据搬运的关系](open-pd.svg)

## 1. 一条外部请求怎样变成多次模型计算

同时传入 `traffic` 和 `pd` 即启用联合模式。直接调用时使用 `predict`，查看明细用 `analyze`，枚举部署用 `search`。省略 `pd` 保留单池行为。只传 `pd` 时沿用原有的固定请求或闭环回放。

| 输入 | 到达的单位 | 长度来源 |
| --- | --- | --- |
| traffic + pd | 一次模型请求 | 全局 prompt、output 或租户的固定与长尾长度 |
| 再加 requests | 一条完整工作流 | 单根 DAG 模板的每个节点 |
| 再加 agent | 一条含条件分支、循环和工具调用的工作流 | 随机展开后的实际节点和上下文 |

DAG 模式下，所有模板节点的 arrival_ms 为零。每个外部到达产生一条新工作流，租户身份沿依赖边传递。流量配置的 seeds 和实际到达数决定抽样轮次与副本数。AgentConfig 提供步骤规则，原来的闭环并发和副本数由外部时钟接管。模板长度与租户长度分布不能叠加。

令任务 g 于 A 到达，节点 i 的最后输出时间为 E，工具耗时为 D。子节点要等全部前序依赖返回。工具组内部仍可按 [quorum 抢先返回](agent-mc.md)。

$$
A_i=\max_{j\in parents(i)}(E_j+D_{ji})+w_i,\qquad L_g=\max_{i\in g}E_i-A_g
$$

入口执行令牌桶、主动拒绝、队列容量和等待期限检查。根节点超时，整条 DAG 一起退出，未执行的工具不计费。已准入任务的后续节点优先尝试可用位置，不再消耗入口令牌。若一个节点需要 D 槽但当前没有空位，仍可调度只生成一个 token 的其他请求。

租户 `max_active` 约束在途任务数，`reserved` 对每个 P 和 D 实例的槽位分别生效。跨租户根请求可以按优先级、到达顺序或加权标签调度。加权标签只使用根请求长度，不预知整个 DAG 的总工作量。

## 2. 如何决定 P 和 D 各开几台

`PDConfig.prefill_instances` 和 `decode_instances` 给出各池的容量上限。省略 `TrafficConfig.pd_scaling` 时按上限静态运行。传入 `PDScaling` 或对应字典时启用弹性调节。最小值均为 1，初始已预热。单池的 min_replicas、max_replicas、target_slots 保留默认值。

```python
from ifsim import PDScaling, TrafficConfig

traffic = TrafficConfig(
    qps=60, arrivals="burst", scale_interval_ms=50,
    idle_ms=350, startup_ms=80, storage_gbs=64, host_gbs=64,
    pd_scaling=PDScaling(
        min_p=1, min_d=1, target_p=1, target_d=2,
        warm_blocks=2, migrate=True,
    ),
)
```

每次检查时，令 Q 为入口和已释放的后续节点队列，P_live 包括正在计算和因 KV 交付仍保留的 P 请求，D_live 包括已预留槽位的请求。迁移中会同时保留源槽和目标槽，在需求统计时扣除重复项 M。

$$
U_P=|P_{live}|+|Q|,\qquad
U_D=|D_{live}|-M+\sum_{i\in Q}\mathbf{1}[O_i>1]
$$

$$
R_s^*=\min(R_s^{max},\max(R_s^{min},\lceil U_s/S_s\rceil)),\qquad s\in\{P,D\}
$$

S 分别为 target_p、target_d，默认取对应实例的批内槽位数。两个池各自计算需求，启动中的实例计入已申请数量。需求持续偏低达到 idle_ms 时，优先选择持有请求较少的实例退出。退出期间停止分配新请求，保留卡时计费，直至对应计算和数据依赖释放。

例如 P 仍持有 1 个请求，D 已预留 3 个请求，队列中有一条输出长度为 1 的请求。上例参数下 P 的目标为 2，D 的目标为 2。若库存只允许 1P＋2D，则 P 保持 1 台。

### 何时真正可用

冷启动先等待 startup_ms。随后按 Planner 的精度、量化元数据和流水段布局汇总每张卡所需权重。一个实例有 G 张卡，流水段数为 H，各段每卡权重为 W。

$$
W_{inst}=\frac{G}{H}\sum_{h=1}^{H}W_h
$$

加载任务进入共享 DMA 队列，消耗全局存储、实例主机、节点 PCIe 和各卡 HBM。PD 流、前缀预热和迁移同时进入[带宽仲裁](cache-fabric.md)。每一事件段按实际分配速率推进，达到全部权重字节后实例才进入路由表。启动、加载和退役期间都计入实际卡时。权重加载期间不能提前执行推理。

## 3. 多租户缓存能共享什么

默认使用租户名建立独立的前缀命名空间。显式设置相同的非空 `prefix_group` 才允许不同租户共享。原始请求的 cache_namespace 继续生效，token 序列也必须逐块相同。共享组名和同名的私有租户采用不同标记。

```python
from ifsim import Tenant

users = (
    Tenant("chat", prefix_group="docs"),
    Tenant("search", prefix_group="docs"),
    Tenant("private"),
)
```

chat 与 search 可共享相同文档前缀。private 只匹配自身历史。这里提供的是缓存键隔离，物理容量和带宽仍共同使用，未建立每个租户独占的 HBM 分区。PrefixCacheConfig.sharing 另行控制对端命中。无模板请求可用 shared_tokens 构造合成前缀。有模板时使用显式 token_ids 和 generated_ids。

按租户报告的命中率取观测窗内到达且最终完成的任务，累计其所有实际执行节点。命中量是回读与重算策略决定后真正跳过的 token。

$$
h_t=\frac{\sum_{g\in t}\sum_{i\in g} hit_i}{\sum_{g\in t}\sum_{i\in g} prompt_i}
$$

### 扩容与缩容时的三类传输

| 时间线事件 | 触发点 | 计费与安全条件 |
| --- | --- | --- |
| cache_warm | 新 P 权重就绪 | 从服务中 P 的 HBM 按前缀深度、使用次数和新近程度选择最多 warm_blocks 块 |
| cache_handoff | 旧 P 不再接收流量，完成原有依赖 | 将可保留的 HBM 块复制到有空位的活跃 P，复制完成后释放源 |
| cache_migrate | 退出中的 D 在 token 安全边界暂停 | 为目标预留槽位，迁移完成后释放源槽，再从目标继续生成 |

P 侧只复制前缀连续、目标尚未持有且有空闲容量的块。目录中正在写入的副本有完成依赖，读取者不能提前消费。目标空间不足时允许丢弃可重算的缓存。退役 P 的 DRAM 和 NVMe 冷块不持久化。设置 migrate=false 可禁用缩容复制和活动 D 迁移，此时 D 保持服务直到原请求结束。

活动请求已采样 G 个 token 时，最后一个 token 尚未反馈进模型。迁移的上下文长度为下式，滑动窗口模型还要截到有效窗口。

$$
N_{move}=L_{prompt}+G-1
$$

使用 [KV 重新分片](kv-reshard.md) 的字节模型计算有效 KV 和递归状态。迁移经过源和目标 HBM，以及同节点 NVLink 或跨节点 PCIe、RDMA。等待时间进入下一次输出间隔。若目标没有槽位或源仍在执行内核，调度器不会提前释放源卡。

## 4. 如何搜索固定 GPU 库存

对每个候选，P、D 最大实例数分别为 p、d，每实例分别占用 g 张 GPU。默认按库存总量枚举整数配比，allow_unused=true 时允许保留余卡。异构部署还受 PDConfig.inventory 各型号数量、分池卡数和小时预算约束。

$$
p g_P+d g_D\le C,\qquad
p g_P c_P+d g_D c_D\le B_{hour}
$$

卡数和小时预算按最坏同时在线的上限检查。实际成本按每段时间内已分配的卡数积分。工具费用按已发起尝试累加。分池价格由 prefill_hourly 和 decode_hourly 指定，两者都为零时使用流量配置的 gpu_hourly。

$$
C_{good}=\frac{\sum_k (n_{P,k}g_Pc_P+n_{D,k}g_Dc_D)\Delta t_k/3600000+C_{tools}}{N_{good}}
$$

- 逐种子检查[队列稳定性](traffic.md)、损失率、租户与总体达标率。任一执行节点超过 TTFT 或最大输出间隔上限、任务超时或不可恢复的工具失败，整条任务不计入有效吞吐。
- 在所有种子中合并观测窗内到达且最终完成的任务，按最近秩取 P95、P99，包括已完成但违约的任务。拒绝和排队超时由损失率另行约束。这里使用经验分位数。
- `max_task_p95_ms`、`max_task_p99_ms` 和 `max_cost_per_request` 限制尾延迟与单位达标任务成本。还可搜索 chunk_sizes、pd_prefill_plans、pd_routings 及 cache_configs。
- `sustainable_qps` 优先最大目标到达率，再依次比较高有效吞吐、低单位成本和低 P99。`goodput` 按达标任务/秒，`throughput` 按模型输出 token/秒，`latency` 按任务 P99，`cost` 按单位成本排序。

### Qwen3.8-27B 三卡对照

[实验脚本](https://github.com/taishan1994/IFSim/blob/main/examples/serving/open_pd.py) · [流量](https://github.com/taishan1994/IFSim/blob/main/examples/serving/open-traffic.json) · [部署](https://github.com/taishan1994/IFSim/blob/main/examples/serving/open-pd.json) · [前缀缓存](https://github.com/taishan1994/IFSim/blob/main/examples/serving/open-cache.json) · [十组原始结果](https://github.com/taishan1994/IFSim/blob/main/examples/serving/open-pd.csv)

在仓库根目录安装 IFSim 后执行。脚本保留所有候选，CSV 中 stable 只代表基础稳定性检查。CLI 进一步应用尾延迟和单位成本约束。

```bash
python examples/serving/open_pd.py
ifsim search examples/models/qwen3.8-27b --device b200 --cards 3 --batches 4 --prompt 512 --output 4 --traffic examples/serving/open-traffic.json --pd examples/serving/open-pd.json --prefix-cache examples/serving/open-cache.json --qps-values 40 60 80 100 120 --objective sustainable_qps --max-ttft-ms 150 --max-tpot-ms 80 --max-task-p95-ms 120 --max-task-p99-ms 150 --max-cost-per-request 0.0001 --limit 10
```

每个外部请求输入 512、输出 4，两个租户共享 256 个前缀 token，块宽 128。每实例单张 B200，P batch 2，D batch 4。初始 1P＋1D，第三张卡按候选分配给 P 或 D 扩容。两个种子分别预热 1 秒、观测 2 秒，突发占每周期的 25%，峰谷比 3。每卡小时价格假设为 5 个成本单位。

约束为 TTFT ≤ 150 ms、最大输出间隔 ≤ 80 ms、达标率 ≥ 95%、P95 ≤ 120 ms、P99 ≤ 150 ms、单位达标任务成本 ≤ 0.0001。

| 目标 QPS | P/D 上限 | 达标任务/s | P95 ms | P99 ms | 每达标任务成本 | 联合筛选 |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 40 | 1/2 | 39.00 | 79.29 | 100.92 | 0.00010111 | 成本超限 |
| 40 | 2/1 | 39.00 | 79.29 | 100.92 | 0.00010288 | 成本超限 |
| 60 | 1/2 | 58.50 | 84.69 | 100.66 | 0.00007030 | 通过，排名第一 |
| 60 | 2/1 | 58.50 | 110.20 | 128.19 | 0.00007056 | 通过 |
| 80 | 1/2 | 79.00 | 129.27 | 169.78 | 0.00005539 | 尾延迟超限 |
| 80 | 2/1 | 76.00 | 155.11 | 193.60 | 0.00005606 | 稳态和尾延迟未通过 |

100 和 120 QPS 的两种配比都未通过稳态检查。60 QPS 两种配置有效吞吐相同，1P＋2D 的单位成本较低，其 P99 也低 27.53 ms。该算例中只生成 4 个 token，未触发活动 D 迁移。2P＋1D 在 60 QPS 时两个种子共发生 4 次扩容，累计预热 1,306,525,696 字节。

### 快速检查 Agent、共享与迁移

另一个[小模型压力算例](https://github.com/taishan1994/IFSim/blob/main/examples/serving/open_agent.py) 使用极短时间尺度和合成模型，方便核对事件。运行 `python examples/serving/open_agent.py`。根请求展开为 plan → a、b 两个分支 → reply。

| 缓存范围 | 外部任务 | 模型请求 | 命中率 | 预热字节 | 活动迁移字节 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 各租户独立 | 19 | 76 | 67.61% | 12,288 | 17,152 |
| 同组共享 | 19 | 76 | 68.42% | 12,288 | 17,152 |

可用 `result.tasks` 查看外部任务结局，`requests` 查看已执行节点，`metrics.tenants` 查看各租户命中和延迟，`metrics.runs` 查看各池卡毫秒与搬运字节。开启 trace 后，以 seed 和 id 对齐 move_decode、cache_migrate、move_complete 和后续 decode 事件。

## 5. 适用范围

本页 pd_scaling 使用 DP=EP=1 的独立弹性实例，可配置固定 TP、PP 和上下文并行布局。两池各保留至少一个实例，库存上限预先划分。v1.15.6 起可改用 role_pool 按多 DP、多 EP 物理组切换角色。示例为短窗口协议与调度验证，没有运行 GPU、真实工具或线上服务。最大 QPS 仅对给定配置、样本和枚举范围成立。

## 多次回放的比较

需要每个随机种子都满足尾延迟、有效吞吐与成本限制时，参见[多种子约束](search.md#seed-scope)。
