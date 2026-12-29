# 跨 DP 调度、KV 迁移与异步复制

从不同并行布局的外部源池同步导入前缀，见[异构 KV 重分片](kv-reshard.md)。

结合 CP、PCP 或 DCP 部署时，参阅[分片迁移、嵌套 Split-KV 和 MLA 计算实例](sharded-kv.md)。

**迁移有两个不同的时间问题。被移动的请求必须等状态完整到达，其他请求可以在复制期间继续运行。** 因此，即使复制时间全部和计算重叠，某个请求的下一次输出仍可能变慢。IFSim 用同一条事件时间线计算 TTFT、逐次输出间隔、TPOT 和整批吞吐。

## 1. 两张 B200 上的 Qwen3.8-27B

在仓库根目录运行 `python examples/models/qwen3.8-27b/dp_migration.py`，得到同目录的 `b200-dp-migration.csv`，共 14 组纯理论结果。每个副本一张 B200，BF16 权重和 KV，每页 16 行，理想 Roofline。A、B、C、D 同时到达，输入各 512 token，实际输出依次为 8、1、16、1。调度只使用固定先验 16。初始轮询使 A、C 落在 DP 0，B、D 落在 DP 1。

```python
import json
from pathlib import Path
from ifsim import DEVICES, Model, Plan, ServingConfig, predict, search, sensitivity

root = Path("examples/models/qwen3.8-27b")
model = Model.from_hf(root)
opts = dict(device=DEVICES["b200"], block=16,
            requests=json.loads((root/"dp-arrivals.json").read_text(encoding="utf-8")),
            serving=ServingConfig(estimator="fixed", initial_output=16,
                                  dp_policy="round_robin", dp_migration="cost_aware",
                                  copy_overlap=1))
plan = Plan(dp=2, batch=2)
r = predict(model, plan, **opts)
print(r.metrics["dp"]["events"][0])
print(r.elapsed_ms, r.tpot_ms, r.output_tps)
```

| 链路和策略 | 允许重叠 | 迁移次数 | 总耗时 ms | 平均 TPOT ms | 输出 token/s |
|---|---:|---:|---:|---:|---:|
| 固定归属 | 0 | 0 | 126.17327 | 6.74052 | 206.066 |
| 机内成本感知 | 0 | 1 | 126.08862 | 6.73165 | 206.204 |
| 机内成本感知 | 0.5 | 1 | 125.95943 | 6.72735 | 206.416 |
| 机内成本感知 | 1 | 1 | 125.83024 | 6.72304 | 206.628 |
| 跨机均衡 | 0 | 1 | 129.64882 | 7.10463 | 200.542 |
| 跨机均衡 | 1 | 1 | 125.83024 | 6.97734 | 206.628 |
| 跨机成本感知 | 1 | 0 | 126.17327 | 6.74052 | 206.066 |

跨机情景人为指定 `Topology(1, 50, 50)`，每节点一张卡，单向带宽为 50 GB/s。平均 TPOT 只统计有至少两个输出的 A 和 C。总吞吐包含四个请求的 26 个输出。示例用于说明依赖关系，不能据此判断生产环境收益。

## 2. 从到达到切换所有权

1. **到达**。每个 DP 副本独立推进。默认 `dp_policy="round_robin"` 按到达顺序轮转。`least_loaded` 优先选择有空槽的副本，再比较预测剩余行数、请求数和副本编号。已提交但尚未完成的计算仍计入负载。新请求不插进已经启动的批次。
2. **选卡**。在副本内复用 [EP 分卡和混合批次](ep-continuous.md)。独立维护每个副本的已完成输出样本和专家热点轮次。固定先验与在线估计参见[长度预测](kv-migration.md)。动态 DP 路径下，闭环请求以全局并发槽补位，传输中的请求仍占一个槽。
3. **试算**。在源和目的均无正在执行的轮次时尝试移动。源端至少有两个请求，候选已持有 KV，目标 EP 队列有槽。对原布局和候选布局各执行一次不提交结果的 Planner 试算。若目标卡容量不足、迁入请求无法执行、原请求进度减少或保守时限检查失败，放弃候选。
4. **复制**。冻结迁移流，保留源页和目的页。重叠计算时把占用页数再加入每卡容量检查，GDN 还保留一份状态。无法容纳并行计算时等复制结束后重试。复制期间端点暂停副本内 EP 迁移，其他副本独立运行。
5. **完成**。到达复制完成事件后才修改 DP 和 EP 归属，释放源缓存。若目的副本尚在计算，迁入请求等下一轮。保留上下文、重算水位、历史 token 时间和初次执行位置。只在计算完成时提交实际输出，完成样本进入当时所在副本的在线历史。

记预测总输出为 Y，输入为 P，上下文已计算 c 行。迁移中的请求计入目的端待执行工作。w 是候选请求剩余工作，a、b 为源和目标。

$$
w_i=P_i+\widehat Y_i-1-c_i,\quad L_r=\sum_{i\in Q_r}w_i,\quad D=L_a-\max(L_a-w,L_b+w)
$$

只考虑 D 大于零的移动。示例第一轮在 25.261192 ms 完成，B、D 结束。A、C 各剩 15 行预测工作，负载从 [30, 0] 变为 [15, 15]，平局时先选 A。预测在决策时无法得知 A 实际只剩 7 个输出。

## 3. 搬运哪些字节

每个 PP 阶段分别核算完整 Attention 层的有效 KV 与线性 Attention 层的常驻状态。有效行 R 受滑窗限制，末页按整页分配、只复制有效行。GQA 按本地 KV 头计，MLA 按潜向量、RoPE 和 DSA 索引键计，量化 scale 计入元素宽度 s。GDN 状态按请求保存一次，不随 R 成倍增长。

$$
V_k=R F_k d s + G_k S_k,\qquad V_{total}=TP\sum_k V_k
$$

F、G 分别是阶段内完整 Attention 和 GDN 层数，d 是每层每行元素数，S 是该 TP 分片单层 GDN 状态字节。对本例逐项计算如下。

| 数据 | 公式 | 字节 |
|---|---|---:|
| 16 层 GQA | 512 × 16 × 2 × 4 × 256 × 2 | 33,554,432 |
| 48 层 GDN 递归矩阵 | 48 × 48 × 128 × 128 × 4 | 150,994,944 |
| 48 层因果卷积状态 | 48 × 4 × 10,240 × 2 | 3,932,160 |
| 合计 | 32 MiB KV 加 147.75 MiB GDN | **188,481,536** |

本例未启用上下文并行。副本间按对应 PP 阶段与 TP 分片传递，TP 并发，PP 串行。连续编号的 GPU 按 TP、EP、PP、DP 从快到慢排列，依据物理编号和每节点卡数判断是否跨节点。N 为复制页数，e 为每页表项字节。页表在目的端重建。下式中的带宽单位均为 B/s。

$$
T=\frac{startup_{us}}{1000}+1000\sum_k\left(\frac{V_k}{BW_{link}}+\frac{2V_k+N e_k}{BW_{HBM}}\right)
$$

本例未启用分页 Attention 后端，表项开销为零。900 GB/s 链路占 0.209424 ms，7,700 GB/s HBM 两端读写占 0.048956 ms。机内合计 0.258380 ms。切换到 50 GB/s 网络后合计 3.818587 ms。

## 4. 允许重叠与实际重叠

设复制从 t 开始，允许重叠比例为 u，取值 0 到 1。u=0 时两端等待整次复制，u=1 时独立请求可以立即计算。迁移请求始终等待完整传输。

$$
t_{resume}=t+(1-u)T,\qquad t_{ready}=t+T
$$

记两端其他计算时间区间为 I。取并集后与复制区间求交，避免两卡同时工作导致重复计数。

$$
T_{hidden}=\left|[t,t+T]\cap\bigcup_j I_j\right|,\qquad T_{exposed}=T-T_{hidden}
$$

示例中 u=1 时 C 在 25.261192 ms 直接继续 Decode，A 最早在 25.519573 ms 恢复。实际耗时取所有请求最晚完成时间减去首个到达时间。重叠已经体现在事件时刻中，不能再从总耗时减一次。若两端没有足够的工作，实际重叠会低于允许上限。

## 5. 迁移收益与约束

`dp_migration="off"` 默认关闭。`balance` 最大化 D，平局时选收益更高的候选。`cost_aware` 要求预测收益严格超过 `min_gain_ms`，优先选择收益最大者。副本内 EP 策略仍使用独立的 `migration` 参数。

令两端原轮耗时为 A、B，试算后为 A'、B'。完整 Decode 队列和查询行均不变时 H 取最小预测剩余输出数，否则 H=1。预测中保守地让新目标批次等待完整复制，源端其他请求可提前恢复。

$$
G=H\max(A,B)-\max\left((1-u)T+HA',T+HB'\right)
$$

机内估算为 15 × (6.753523 − 6.704543) − 0.258380 ≈ 0.47631 ms。跨机复制代价超过预计收益，因此成本感知策略拒绝。实际 A 较早结束，C 决定总耗时，跨机异步强制均衡仍能略微提升总吞吐，但 A 的下一次输出被延后。该差异反映了预测误差和判断窗口的局限。

候选时限筛选按完整复制加一次新计算保守检查。最终 TTFT、ITL 和 TPOT 来自逐 token 时间戳。指定 `target_ttft_ms` 和 `target_tpot_ms` 后，搜索会过滤实际回放违约的方案。

## 6. Planner 搜索与结果字段

```python
rows = search(model, 2, batches=[2], dp_sizes=[2], **opts,
              dp_policies=["round_robin", "least_loaded"],
              dp_migration_policies=["off", "balance", "cost_aware"],
              copy_overlaps=[0, .5, 1])
for x in rows:
    print(x.execution["serving"], x.output_tps, x.metrics["dp"]["hidden_ms"])
print(sensitivity(model, plan, "copy_overlap", [0, .5, 1], **opts))
```

```shell
python -m ifsim search examples/models/qwen3.8-27b --cards 2 --dp-sizes 2 --batches 2 --device b200 --block 16 --requests examples/models/qwen3.8-27b/dp-arrivals.json --estimator fixed --initial-output 16 --dp-migration-policies off cost_aware --copy-overlaps 0 0.5 1
```

| 字段 | 含义 |
|---|---|
| metrics.dp.assignments | 动态路径每次分配时的各副本负载及选中副本 |
| metrics.dp.events | 源和目的 DP、EP、KV 与状态字节、复制起止、解除阻塞、估算收益和实际重叠 |
| metrics.dp.rejected | 容量、进度、时限或成本导致的候选拒绝次数 |
| metrics.dp.active_ms、tokens、rounds | 各副本执行轮耗时、查询行数与轮次 |
| metrics.migration | EP 与 DP 迁移合计，包含完整复制时间 |
| timeline[].pinned_pages | 本轮计算期间额外保留的传输页数，已计入峰值显存 |
| requests[].initial_replica、replica | 首次执行和最终所属副本 |

本页采用同构副本和默认单笔跨 DP 传输，两个端点在轮次边界时才可启动。多笔复制共享端口和 HBM 的计算见[并发迁移与资源争用](concurrent-migration.md)。复制直接写入目标页，不模拟额外中转缓冲、脏页追踪和异构重分片。重叠比例是情景参数，结果不包含实测校准。
