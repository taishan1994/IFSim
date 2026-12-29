# Agent DAG 与任务级联合搜索

动态循环、工具超时和多种子统计，参见[Agent 随机仿真与尾延迟搜索](agent-mc.md)。

一条 Agent 任务中，规划、两次工具调用和汇总可能产生 4 个模型请求。只要其中一次关键调用太慢，用户就要等。v1.15.2 在 [缓存与 PD 事件时钟](cache-fabric.md) 上回放整个依赖图，同时保留每个请求的 TTFT、最大输出间隔和命中详情。

下面用 Qwen3.8-27B 的 3 条重叠任务说明计算。每条任务有 4 个请求，只有最后的 16 个 token 算最终答案。给定同样的 3 张卡总数，1P＋2D 和 2P＋1D 使用不同的卡型配比，示例同时比较了成本。

## 1. 分支何时可以执行

```text
                         a 完成 ── 工具 A 返回 ─┐
plan 完成 ── 等 2 ms ──┤                       ├── reply 到达 ── 排队、回读、推理
                         b 完成 ── 工具 B 返回 ─┘
```

一个节点是一次模型请求。单父用 `parent_id`，多父用有序的 `parent_ids`，两者互斥。请求数组可以乱序。Planner 先检查缺失父节点、重复 ID、环和跨命名空间依赖，再按拓扑顺序展开。一个弱连通分量计作一条任务。多个根最终汇合时也只算一条任务。

父请求 j 的最后一个 token 完成于 E，工具独立耗时为 D。每条边的返回时刻为 R。子轮 i 必须等所有父边返回，随后再等 `think_ms`，且不能早于显式 `arrival_ms`。

$$
R_{ji}=E_j+D_{ji},\qquad A_i=\max\left(A_i^{input},\max_{j\in P_i} R_{ji}+w_i\right)
$$

工具调用可以和其他分支的模型计算、传输及工具执行重叠。汇合等待 `join_wait_ms` 是最晚与最早返回之差。首 token 计时从 A 开始，任务延迟包含所有等待。引擎实际排队和资源竞争已经反映在 E 中。

例如下面是独立的汇合节点配置片段。实际运行还要给出 a 和 b 两个父请求。

```json
{
  "id": "reply", "parent_ids": ["a","b"], "prompt": 247, "output": 16,
  "context_limit": 1296, "keep_first": 768, "tool_seed": 152,
  "tool_delays": {"a": [[25,3],[120,1]], "b": [[60,1],[160,1]]}
}
```

每对数为耗时毫秒和正权重，按权重之和归一化。未指定的边耗时为零。上例 A 有 75% 概率耗时 25 ms，25% 概率耗时 120 ms。B 两种耗时各占一半。若父节点同时完成，最后返回耗时的期望为 0.375 × 60 + 0.125 × 120 + 0.5 × 160 = 117.5 ms。实际回放逐边采样，父请求也可能错时完成。

每条边用 `tool_seed`、父 ID 和子 ID 确定随机序列。保持这三个值就能在所有候选中复用同一组工具耗时。查看 `tool_delays_ms`、`tool_returns_ms`，或开启 `trace` 查看 `tool_return` 事件。一次运行是一个可复现样本。研究分布尾部时应更换种子并增加任务数。

## 2. 汇合后有多少历史可以复用

第一个父节点提供完整历史和生成结果，其他父节点按声明顺序只贡献生成结果。这样公共历史只出现一次，工具返回先后也不会改变提示顺序。首父必须有完整的输入 ID，所有父节点都要提供完整 `generated_ids`。子轮提供的 `prompt` 和 `token_ids` 只计新增输入。工具返回的文本、模板分隔符等需预先编码到工作负载。

$$
X_i^{raw}=X_{p_1}\Vert Y_{p_1}\Vert Y_{p_2}\Vert\ldots\Vert Y_{p_k}\Vert U_i
$$

`context_limit` 是当前轮的输入和输出总预算。为输出 O 留出空间后，提示最多保留 L 个位置。超限时固定前 K 个 token（`keep_first`，默认 0），其余保留末尾最新内容。没有显式预算时不自动截断，最终仍受模型上下文上限约束。

$$
L=\min(|X_i^{raw}|,C_i-O_i),\qquad X_i=X_i^{raw}[0:K]\Vert X_i^{raw}[|X_i^{raw}|-L+K:]
$$

| 步骤 | 输入长度 | 输出长度 |
| --- | ---: | ---: |
| plan | 1024 | 17 |
| a、b 各自 | 1024 + 17 + 239 = 1280 | 9 |
| reply 展开 | 1280 + 9 + 9 + 247 = 1545 | 16 |
| reply 截断 | 1296 − 16 = 1280 | 16 |

reply 删除中间 265 个位置，留下最早 768 和最新 512 个位置。下一轮从截断后的序列继续增长。Radix Tree 重新匹配已知 ID 的连续前缀。即使尾部 ID 未变，前面被删除的内容也可能改变其 KV。示例最佳配置中每轮 reply 实际命中 512 个 token，少于保留的 768 个前缀位置。

## 3. 未来复用收益如何影响缓存

两个选项可以独立使用。都依赖 `PrefixCacheConfig(topology=...)`。它们读取已知工作负载中的未来匹配信息，适合离线评估。线上系统需要另行预测这些信息。

### 淘汰与准入

`policy="future"` 先统计所有未准入请求中块 b 的潜在引用次数 N。仅统计完整、可匹配并给首 token 留出计算位置的路径。每次准入即扣除本轮引用。将生成该块的计算轮耗时按轮内 token 数均摊，得到重算价值估计。

$$
c_b=T_{round}\frac{B}{Q_{round}},\qquad V_b=N_b c_b
$$

优先淘汰 V 最小的可选块，相同时优先淘汰较久未用的块。沿用已有的固定引用、叶节点和前缀约束。所有层都满时，新块价值低于最小可淘汰值就拒绝写入。N 统计潜在请求，不能保证每次都实际命中。

### 工具等待窗口内主动预取

`prefetch_policy="future"` 继承 TTFT 余量排序。最后一个父请求计算结束后，若距离子轮到达仍有 W 毫秒，选择本地连续匹配最长的位置。依次估计冷块回读和必要的换出耗时 F。若 HBM 已满，选择当前路径外、未被占用且价值最低的热块 v。空闲槽对应零替换代价。

$$
G_b=V_b-V_v-\max(0,F_b-W)
$$

G 为正才提交。换入时先把冷块读到暂存区，再把被替换块写回原冷槽，两者在交换完成前被固定。读者会等待未完成的传输。每段都参与 PCIe、NVMe、HBM 和 DMA 竞争。暂存区容量沿用上版假设，未另行扣减。

`metrics.prefix_cache.prefetch_blocks` 计逻辑块，`prefetch_bytes` 计所有预取段字节，`prefetch_gain_ms` 是提交时估计的累计收益。轨迹中的 `cache_prefetch` 与 `cache_offload` 能核对真实模拟传输时间。评分未预知其他请求受到的间接干扰，所以还需比较最终任务吞吐。

## 4. 如何判定任务达标并选择部署

任务从最早根请求实际到达开始，到最后一个节点完成为止。任务内多个 `task_budget_ms` 取最小值。若任一请求违反 TTFT 或最大相邻 token 间隔，或整条任务超出预算，整个任务不计入有效吞吐。请求级 `joint_slo` 仍单独报告。

$$
L_g=\max_{i\in g} E_i-\min_{i\in roots(g)} A_i,\qquad
I_g=\mathbf{1}[L_g\le B_g]\prod_{i\in g}\mathbf{1}[SLO_i]
$$

设整个工作负载从首次到达到最后响应经历 T 毫秒，小时成本为 H。有效输出仅累计达标任务叶节点的输出 O。失败任务仍消耗时间和卡时。

$$
G_{task}=\frac{1000\sum_g I_g}{T},\qquad
G_{token}=\frac{1000\sum_g I_g\sum_{i\in leaves(g)}O_i}{T},\qquad
C_{good}=\frac{HT}{3600000\sum_g I_g}
$$

单池 H 为卡数乘 `gpu_hourly`，分离部署按 P、D 卡数分别乘 `prefill_hourly`、`decode_hourly`。不计外部工具 API 费用、存储价格、能耗或响应后的后台排空。没有达标任务时单位成本为 null，任务搜索跳过该候选。

| Planner 目标 | 第一排序依据 | 同分时依次比较 |
| --- | --- | --- |
| `task_goodput` | 最大达标任务数/秒 | 低单位成本、低 P95 |
| `task_cost` | 最低每达标任务成本 | 高有效吞吐、低 P95 |
| `task_latency` | 最低任务 P95 | 高有效吞吐、低单位成本 |

三个目标均支持 `max_task_ms`（所有任务的最大耗时硬上限）、`min_task_goodput`（任务/秒下限）和 `max_cost_per_task`（单位成本上限）。成本目标或成本上限需要显式价格。可叠加原有卡数、库存、小时预算、缓存容量和命中率限制。要查看所有任务的违约原因，检查 `metrics.tasks`，而非只看请求级平均值。

## 5. 复现实例与核算

在仓库根目录安装 IFSim 后执行。脚本同时生成 CLI 所需的三个 JSON 文件。Python 的 `predict` 和 `analyze` 可固定一项缓存配置查看详细报告，`search` 枚举缓存和 P/D 配比。

```bash
python examples/serving/agent_dag.py
ifsim search examples/models/qwen3.8-27b --device h200 --cards 3 --batches 3 --requests examples/serving/dag-requests.generated.json --pd examples/serving/dag-pd.generated.json --cache-configs examples/serving/dag-configs.generated.json --prefill-chunk-size 256 --objective task_goodput --max-task-ms 1500 --max-cost-per-task 0.01 --limit 6
```

[工作负载与搜索脚本](https://github.com/taishan1994/IFSim/blob/main/examples/serving/agent_dag.py) · [六个候选的原始 CSV](https://github.com/taishan1994/IFSim/blob/main/examples/serving/agent-dag.csv)

P 使用 B200，D 使用 H200，假设每卡每小时分别为 5 和 3 个成本单位。每条任务预算 1000 ms，候选硬上限 1500 ms，未额外限制单轮 TTFT 或 TPOT。每位置 HBM 384 MiB、DRAM 1 GiB，块和 chunk 均为 256。3 个根请求每隔 180 ms 到达。

| P/D | 淘汰 | 预取 | 提前读块 | 任务 P95 ms | 达标任务/s | 每达标任务成本 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1/2 | future | slack | 0 | 734.54 | 2.741 | 0.001115 |
| 1/2 | future | future | 0 | 734.54 | 2.741 | 0.001115 |
| 1/2 | lru | slack | 0 | 772.79 | 2.648 | 0.001154 |
| 2/1 | lru | slack | 0 | 828.05 | 2.545 | 0.001419 |
| 2/1 | future | slack | 0 | 828.05 | 2.545 | 0.001419 |
| 2/1 | future | future | 1 | 895.77 | 2.389 | 0.001512 |

1P＋2D 的两个最优候选并列，主动预取没有发起搬运。2P＋1D 提前读入一块后吞吐反而下降。可以固定路由并开启 `trace`，检查换出、后续命中和链路竞争各自的影响。

| 任务 | 工具 A / B 耗时 ms | 汇合等待 ms | 截断 token | 任务延迟 ms |
| --- | ---: | ---: | ---: | ---: |
| t0 | 25 / 60 | 78.07 | 265 | 700.63 |
| t1 | 25 / 60 | 56.53 | 265 | 649.82 |
| t2 | 25 / 160 | 167.30 | 265 | 734.54 |

三个任务都达标。最后响应在 360 + 734.54 = 1094.54 ms，因此有效吞吐为 3 / 1.09454 ≈ 2.741 任务/秒，最终答案吞吐约 43.85 token/s。小时成本为 5 + 2 × 3 = 11，平均每条达标任务花费约 0.001115 个成本单位。

这里的 P95 采用最近秩，3 个样本时等于最大值。结果只说明这一条合成轨迹。本例不执行实际工具，也未引入工具服务端排队。v1.15.3 可通过 AgentConfig 加入工具失败重试、取消与抢先返回。
