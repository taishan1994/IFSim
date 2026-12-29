# 输出长度预测与 KV Cache 跨卡迁移

结合 CP、PCP 或 DCP 部署时，参阅[分片迁移、嵌套 Split-KV 和 MLA 计算实例](sharded-kv.md)。

**先估计每个请求还要执行多少行，再比较保持原布局和迁移后的整轮耗时。** 两张卡上的剩余 token 数更接近，整轮也可能变慢。共享专家的执行时间、Attention 的关键路径和 KV 复制时间都会影响结果。

默认沿用[多 EP 持续批处理](ep-continuous.md)的已知长度、固定源端模式。以下计算均为纯理论回放，使用模型结构、硬件规格和请求轨迹，未使用实测拟合系数。

## 1. 重现第 7 轮的决定

在仓库根目录执行。示例使用 8 张 B200、TP=2、EP=4、每源端 2 个并发槽、FP8 线性层、BF16 KV、每页 16 行和默认理想 Roofline。

```python
import json
from pathlib import Path
from ifsim import DEVICES, Model, Plan, ServingConfig, predict, search, sensitivity

root = Path("examples/models/deepseek-v32")
model = Model.from_hf(root)
plan = Plan(tp=2, ep=4, batch=2)
opts = dict(device=DEVICES["b200"], quant="fp8", block=16,
            requests=json.loads((root/"ep-arrivals.json").read_text(encoding="utf-8")),
            serving=ServingConfig(estimator="online", initial_output=8,
                                  quantile=.75, migration="cost_aware"))
r = predict(model, plan, **opts)
print(r.timeline[6]["migration"])
print(r.metrics["forecast"], r.metrics["migration"])
```

| 策略 | 迁移次数 | 复制总量 B | 迁移总耗时 ms | 整条轨迹 ms | 平均 TPOT ms | 输出 token/s |
|---|---:|---:|---:|---:|---:|---:|
| off | 0 | 0 | 0 | 177.50857 | 14.72108 | 377.447 |
| balance | 2 | 60,980,480 | 0.04180 | 177.44470 | 14.71486 | 377.582 |
| cost_aware | 1 | 16,662,272 | 0.01142 | 177.42149 | 14.71275 | 377.632 |

第 7 轮开始时，4 个 EP 源端的预测剩余工作量为 **[3, 4, 4, 71]**。请求 J 已经计算了 97 行，预计还需执行 3 行。从源端 3 移到源端 2 后，负载变为 [3, 4, 7, 68]。下面逐项复算这次决定。

1. 每层每个 TP 分片包含 512 维 MLA 潜向量、64 维 RoPE 和 128 维 DSA 索引键。每个数占 2 B，每卡复制 97 × 61 × 704 × 2 = 8,331,136 B。两个 TP 分片合计 16,662,272 B。
2. 新增页数为 ceil(97 / 16) = 7，目标端已有 16 页，复制阶段合计 23 页。按整页分配，单卡 KV 占 23 × 16 × 61 × 704 × 2 = 31,606,784 B。末页只传 1 行有效数据。
3. 两个 TP 分片并行传输。每卡单向链路 900 GB/s，HBM 7,700 GB/s。链路用时 0.009257 ms，源读和目的写合计 0.002164 ms。默认启动开销为零。
4. 原布局需要 13.431719 ms，新布局计算需要 13.337192 ms。扣除 0.011421 ms 复制开销，本轮节省 **0.083106 ms**。后续各轮重新计算，整条轨迹节省 0.087079 ms。数值只适用于本例。

## 2. 调度器能看到什么

轨迹仍需填写 `Request.output`，用于检查上下文是否合法、模拟何时停止生成和事后评分。实际服务中可用历史请求构造轨迹。预测模式的调度器只读取已经到达的请求属性、已生成数量以及本副本之前完成的样本。新请求首次进入待调度队列时记录初始预测，排队期间也会更新。

记输入长度为 P，已发出 token 数为 g，已写入 KV 的上下文行数为 c，模型上下文上限为 C。先验 b 优先取请求的可选字段 `predicted_output`，否则取 `initial_output`，默认 128。预测的是总输出长度，包含已生成的 token。

| estimator | 预测规则 |
|---|---|
| oracle | 默认对照，直接使用真实输出长度 |
| fixed | 使用先验，达到预测边界仍未结束时再增加一个先验长度 |
| online | 从本 DP 副本已完成的输出长度中筛选严格大于 g 的样本，取条件分位数。无样本时回退到 fixed |

$$
B(g)=b(1+\lfloor g/b\rfloor),\qquad S_g=\operatorname{sort}([y_i\mid i\in H,\ y_i>g])
$$

$$
\widehat Y=\min\left(C-P,\begin{cases}S_g[\lceil q|S_g|\rceil] & \text{online},\ |S_g|>0 \\ B(g)&\text{otherwise}\end{cases}\right)
$$

上式用于两种预测模式。样本下标从 1 开始，保留重复值，q 默认 0.75。例如已完成长度为 [1, 3, 4]，取中位数，g=0 时预测 3，g=3 时只剩 4，g=4 时使用先验续估。已经结束的短请求往往更早进入样本，冷启动阶段可能低估长尾。预测误差不代表模型精度实测。

$$
K_i=P_i+\widehat Y_i-1,\qquad L_r=\sum_{i\in Q_r}(K_i-c_i)
$$

最后一次采样结果无需回送。L 包含排队请求和被抢占后待重算的行。`least_loaded` 对未启动请求按槽位和 L 分卡。`round_robin` 保留轮转初始分配。两种策略均可启用迁移。

- `preemption="none"` 按 K 做滚动预留，使用窗口时先截断再向上取整到页。低估后续订可能超过容量，此时返回 Incompatible，搜索会跳过该方案。
- `recompute` 按本轮实际页数执行，保留原有抢占与重算逻辑。单源端没有跨卡选择，在这种设置下预测可能只影响报告。

## 3. KV 所有权切换

每个 DP 副本单独推进。在一次 EP 同步结束后，先处理到达和队列分配，再对原布局试算一轮。默认 `migration="off"`。开启迁移后，每轮最多移动一个已有 KV 的请求，支持分块 Prefill 和 Decode。

源端 a、目的端 b、请求剩余工作量 w 必须满足下式。目的队列还需留有并发槽。上次移动后跳过 `cooldown` 个完整轮次，默认 2。

$$
L_b+w<L_a,\qquad D=L_a-\max(L_a-w,L_b+w)
$$

复制期间源页保持有效。目标端为已有驻留请求和迁入请求预留页，检查每个 PP 阶段的权重、KV、页表和系统保留显存，再用完整 Planner 检查启动计算时的工作区、激活和专家接收缓冲。两阶段按峰值取大，直接写入目标页。复制完成后释放源页，保留进度、历史输出时间和重算水位。

设有效行数 R 为上下文 c 与窗口上限的较小值，无窗口时取 c。每页 B 行，每层每行 d 个元素，精度宽度 s 包含分组量化 scale。GQA 取本地 KV 头数乘头维度再乘 2。MLA 取潜向量、RoPE 和索引键维度之和。第 k 个 PP 阶段有 F 层。

$$
N=\lceil R/B\rceil,\quad V_k=R F_k d s,\quad V_{total}=TP\sum_k V_k
$$

$$
T_{copy}=\frac{startup_{us}}{1000}+1000\sum_k\left(\frac{V_k}{BW_{link}}+\frac{2V_k+N e}{BW_{HBM}}\right)
$$

带宽单位 B/s，时间单位 ms。e 为本地重建的每页表项字节数，未启用分页后端时为零。对应 TP 分片同时复制，PP 阶段串行。配置 Topology 后，跨节点使用 Planner 的 network_rate，节点内使用设备链路。模型将启动、链路和两端 HBM 访问串行相加，副本内 EP 迁移同步执行。另见[跨 DP 迁移和异步重叠](dp-migration.md)。

## 4. 何时值得迁移

用推迟了复制时间的时钟重新执行整组试算，重新分配专家负载并检查 TTFT、逐 token 间隔和页预算。迁入请求必须实际执行。原本能执行的请求不能减少查询行数，暂停驻留的请求不能被额外驱逐。如果当前轮末已超过任一就绪请求的首 token 或下一 token 截止时间，保守拒绝迁移。

$$
G=H(T_{base}-T_{trial})-T_{copy}
$$

两种布局执行完全相同的纯 Decode 请求时，H 取活跃请求中最小的预测剩余输出长度。其他情况 H=1。该估算假设当前轮耗时差保持不变，未来请求到达、上下文增长及专家热点变化均会引入偏差。回放实际只收取本轮费用，每轮重新决策。

- `balance` 优先最大化负载下降 D，平局时取更大的 G，允许负收益。
- `cost_aware` 要求 G 严格大于 `min_gain_ms`，默认 0。优先最大化 G，平局时取更大的 D。
- 选中后整组耗时等于复制时间加最长源端路径。`ops_ms.kv_migration` 已包含在轮耗时、TTFT、ITL 和吞吐统计中，无需重复相加。

**反例**。运行 `python examples/models/deepseek-v32/kv_migration.py` 生成同目录的 `kv-migration.csv`。首批 8 个请求轮转分配，两个长请求都在源端 0，启动开销设为 5 微秒。online 下 balance 复制 21,987,328 B，首批完成时间从 59.25482 增至 59.32026 ms。cost_aware 拒绝这次迁移。第二批固定在 500 ms 到达，空闲间隔掩盖了首批差异，因此还要检查分批完成时间。三种估计器中 fixed 和 online 的初始平均绝对误差分别为 5.667 和 4.667 token。

## 5. 搜索和核对结果

```python
rows = search(model, 8, batches=[2], ep_sizes=[4], **opts,
              migration_policies=["off", "balance", "cost_aware"])
for x in rows:
    print(x.plan, x.execution["serving"], x.output_tps)
print(sensitivity(model, plan, "quantile", [.5, .75, .95], **opts))
```

```shell
python -m ifsim predict examples/models/deepseek-v32 --device b200 --tp 2 --ep 4 --batch 2 --quant fp8 --requests examples/models/deepseek-v32/ep-arrivals.json --estimator online --initial-output 8 --migration cost_aware --block 16
python -m ifsim search examples/models/deepseek-v32 --device b200 --cards 8 --ep-sizes 4 --batches 2 --quant fp8 --requests examples/models/deepseek-v32/ep-arrivals.json --estimator online --initial-output 8 --migration-policies off balance cost_aware --block 16
```

`analyze` 的 prediction 和 `predict` 使用同一回放。搜索按轨迹实得吞吐或延迟排名，给定迁移策略列表时覆盖单一策略。EP=1 可运行长度预测，开启迁移需要 EP>1 的 MoE 计划。

| 字段 | 核对内容 |
|---|---|
| metrics.forecast | 首次入队预测对真实输出的 MAE、带符号偏差和低估请求数 |
| timeline[].predicted_outputs、history_count | 预测或迁移开启时，每轮决策前的总长度和在线历史样本数 |
| timeline[].migration | 迁移前负载、候选拒绝原因计数和最终事件。未通过初筛的候选不计入拒绝数 |
| event | 源端、目的端、有效行、页数、目标显存、链路与 HBM 时间、预测收益 |
| requests[] | 初始预测、首次执行源端 initial_rank、最终 ep_rank、迁移次数和逐 token 时刻 |
| metrics.migration | 总次数、全 TP 复制字节数、各副本迁移时间之和。独立副本可并行，不能把该和直接当成端到端延迟 |
