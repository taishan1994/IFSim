# 搜索部署方案

[交互示例](b200-slo.md)比较 Qwen3.8-27B 单卡 B200 下 BF16 和 NVFP4 的并发与吞吐。

要让融合、事务对齐、Tile、物理链路和客户端时间直接影响候选排名，参见[端到端精细计价与逐场景复核](integrated.md)。

使用历史到达量预测未来负载并比较多窗角色序列，参见[历史流量预测与多窗口 MPC 调度](mpc.md)。

在同一批 GPU 上切换 P、D 和混合实例，参见[固定库存下的弹性 PD 与混合部署](role-pool.md)。

在固定 GPU 库存和任务尾延迟约束下搜索 P/D 配比时，参见[开放流量下的弹性 PD 与 Agent 调度](open-pd.md)。

如需联合搜索到达率、批大小和 GPU 实例上限，参见[开放流量、弹性部署与可持续 QPS](traffic.md)。

在任务 P95、P99 和单位成本约束下搜索并发，参见[Agent 随机仿真与尾延迟搜索](agent-mc.md)。

按任务延迟、达标任务数和单位成本比较候选，参见[Agent DAG 与任务级联合搜索](agent-dag.md)。

要比较缓存拓扑、回读策略和热点复制的有效吞吐，参见[缓存链路仲裁与 Agent 多轮复用](cache-fabric.md)。

按实算命中率、HBM 预留和延迟目标搜索缓存配置，参阅[Prefix Cache 复现实例](prefix-cache.md)。

按 GPU 型号库存、每卡小时单价和总预算筛选方案，参阅[PD 有效吞吐搜索](pd-resources.md)。

两池合计卡数固定时，使用 [PD 实例配比和最大吞吐搜索](pd.md) 同时检查每个请求的 TTFT 和所有输出间隔。

用 `kv_sources` 枚举源布局，联合搜索目标并行度和融合行数，参阅[异构 KV 重分片与分布式 DSA](kv-reshard.md)。

结合 CP、PCP 或 DCP 部署时，参阅[分片迁移、嵌套 Split-KV 和 MLA 计算实例](sharded-kv.md)。

[上下文并行搜索](context-parallel.md)通过 `--cp-sizes`、`--pcp-sizes`、`--dcp-sizes` 联合枚举。默认三者均为 1，DCP 不额外占用卡数。可用 `--cp-algorithms`、`--ring-overlaps`、`--rank-orders` 对比布局、重叠比例和卡位排布。

[跨 DP 调度、KV 迁移与异步复制](dp-migration.md)用两张 B200 上的 Qwen3.8-27B 复算状态传输、重叠时间和吞吐。

[输出长度预测与 KV 跨卡迁移](kv-migration.md)介绍在线分位数、迁移成本和 Planner 策略搜索，并给出 8 张 B200 上的两组理论算例。

## 单卡 B200 能维持多少并发

Qwen3.8-27B，BF16 权重和 KV，每条输入 8192、输出 1024，单请求 Prefill 分块上限 8192，整轮预算采用默认的 16384。每条 TTFT ≤ 2000 ms，每个相邻输出间隔 ≤ 30 ms。设并发为 C，客户端同时提交 C 条，每完成一条立即补位，合计 10C 条。按[双约束调度](dual-slo.md)重放。

| 并发 | 请求数 | 最慢 TTFT ms | 最长输出间隔 ms | 输入 tok/s | 输出 tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 204.81 | 6.778608 | 1148.16 | 143.52 |
| 4 | 40 | 828.46 | 29.999929 | 4091.84 | 511.48 |
| 8 | 80 | 1682.44 | 29.999955 | 7159.49 | 894.94 |
| **9** | **90** | **1898.83** | **29.999965** | **7810.72** | **976.34** |
| 10 | 100 | 2116.46 | 29.999865 | 8423.65 | 1052.96 |

**理论上限为 9 并发。** 10 并发有 1 条请求首 Token 超时。每条首个输出需要约 415.35 TFLOP，即使按 2250 TFLOP/s 计算，11 条首批请求也至少需要 2.031 秒。因此从 1 到 10 逐档检查即可。

在仓库根目录运行 `python examples/models/qwen3.8-27b/concurrency_8192.py`。脚本按并发数生成 10C 个请求，通过 `closed_loop=True` 逐条补位，完整重放每档请求。结果输出至同目录的 `b200-concurrency-8192.csv`。

9 并发每轮最多处理 16384 行。90 条请求总耗时 94.39330 秒，平均 TPOT 8.87439 ms，92070 个输出间隔均达标。输入吞吐为 737280 / 94.39330，输出吞吐为 92160 / 94.39330。最长间隔几乎耗尽 30 ms 预算。模型未计入调度、采样、启动和实际硬件利用率损失。以上为 IFSim 双约束调度的理论估计，不能直接当作 vLLM 实测性能。

如果 10C 条均在零时刻到达，排队计入 TTFT。此时没有达标并发。C = 1 时末条 TTFT 为 64.419 秒。C ≥ 2 时至少 20 条提示词的总计算量已超过 2 秒的卡上算力预算。

## 搜索参数

启用[双约束](dual-slo.md)时，`--target-ttft-ms` 按每个请求检查首 Token 的到达延迟，`--target-tpot-ms` 按每个相邻输出间隔检查，任一超限即跳过候选方案。

[动态分块搜索](dynamic.md)支持用 `--target-tpot-ms` 限制每次输出间隔。原有 `--max-tpot-ms` 继续约束平均 TPOT。

指定 [请求轨迹](continuous.md) 后，批量候选表示每副本并发上限。搜索会重放同一批请求，比较完成时间、平均 TTFT 和吞吐。

支持 `--chunk-sizes 256 512 1024` 联合搜索并行方案与模型分块大小。用 `--max-mixed-ms` 约束已有请求的最长混跑间隔。详见[混合批次示例](chunked.md)。

## 固定方案

在仓库根目录安装后运行。默认设备 H100 SXM，输入 512、输出 128，权重与 KV 都使用 BF16。

```bash
python -m ifsim predict examples/models/qwen3-8b --tp 2 --batch 4 --json
```

JSON 返回一个数组，包含 plan、全局 requests、各 PP 阶段 stages（字节）、peak_gib、fits、ttft_ms、tpot_ms、output_tps 和两阶段逐算子耗时。固定方案超出容量仍返回分解，并以退出码 1 结束。

## 四卡 Qwen3‑8B

```bash
python -m ifsim search examples/models/qwen3-8b --cards 4 --batches 1 4 16 --prompt 2048 --output 256
```

<!-- qwen -->

加上 `--objective latency` 按单请求总耗时排序。下表使用相同候选集合。

<!-- latency -->

吞吐优先允许更高并发，延迟优先倾向于小批量。比较相同业务负载时要先看全局请求数。若需严格固定并发，按下面的 Python 示例过滤。

## 八卡 DeepSeek‑V3.2

```bash
python -m ifsim search examples/models/deepseek-v32 --cards 8 --dtype int4 --batches 1 4 --prompt 4096 --output 128
```

<!-- deepseek -->

这里假设所有矩阵都可按每个参数 0.5 字节存储。该结果不能证明某个量化检查点可直接运行。建议增加预留，并同时查看 [MoE](moe.md) 和 [DSA](dsa.md) 的假设。

## 约束和排序

枚举恰好用满指定卡数的全部整数分解，剔除形状不合法、任一阶段超显存或超出延迟上限的方案。在指定 batch 集合内查找，默认集合为 1、2、4、8、16、32、64。吞吐模式按全局输出速度降序，同分优先 TTFT 更短者。命令行默认显示前五个，可用 `--limit` 调整。

```python
from ifsim import Model, search

model = Model.from_hf("examples/models/qwen3-8b")
plans = search(model, 4, batches=[1, 2, 4, 8, 16], max_ttft_ms=300,
               max_tpot_ms=10, objective="throughput")
best = next((r for r in plans if r.plan.requests == 16), None)
print(best.plan if best else "无满足条件的方案")
```

命令行用 `--max-ttft-ms` 和 `--max-tpot-ms` 设置约束。没有可行解时返回空数组（JSON）或提示，退出码 1。参数不合法时退出码 2。

## 多种子约束 {#seed-scope}

把不同突发样本合并后计算 P99，可能掩盖某次回放的长尾。v1.15.9 为单池开放流量、开放 PD 和 MPC 增加 `TrafficConfig.slo_scope`。两种模式都逐种子检查样本数、队列增长、损失率、任务和租户达标率。以下区别适用于搜索时追加的限制及排序。

| 指标 | 默认 `pooled` | `per_seed` |
| --- | --- | --- |
| 任务最大延迟、P95、P99 | 合并各次测量窗内到达且最终完成的任务后计算 | 各种子分别计算，取最大值 |
| 有效任务数/s、输出 token/s | 各种子的算术平均 | 取最小值 |
| 单位达标成本 | 全部运行成本之和除以全部达标任务数 | 各种子分别计算，取最大值 |
| PD 最低前缀命中率 | 汇总命中 token 与输入 token 后求比值 | 每个种子都须满足 |

在 `tests/test_traffic_limits.py` 的小模型中，种子 0、1、2 的开放混合组 P99 分别约 0.00390、0.00754、0.00390 ms，合并后 P99 是 0.00497 ms。若上限为 0.006 ms，默认方式接受，逐种子方式拒绝。这里取最近秩分位数。逐种子检查只约束实际回放的样本，不能提供未观测流量的概率保证。

```python
from ifsim import Model, TrafficConfig, Tenant, Length, search

model = Model(128, 2, 8, 2, 16, 256, 512, 4096)
cfg = TrafficConfig(qps=1000, arrivals="poisson", duration_ms=100,
                    warmup_ms=0, seeds=[0, 1, 2], gpu_hourly=3,
                    tenants=[Tenant("a", output=Length(1, 50, 1.1))],
                    slo_scope="per_seed")
rows = search(model, 1, batches=[4], prompt=32, output=4, traffic=cfg,
              max_task_p99_ms=0.01, min_task_goodput=500, objective="cost")
print(rows[0].metrics["search_metrics"])
```

开放流量开启精细事件重放时，可以让多个批大小和到达率候选共同参与成本与 Pareto 搜索。传入 `pareto=True` 后，默认保留有效 QPS 最大、P99 延迟和单位达标成本最小的非支配候选。详细的候选成本表见 `pricing.fine_multi_search`。

```python
rows = search(
    model, 1, traffic=cfg, batches=[1, 2, 4], qps_values=[500, 1000, 2000],
    integrated={"sensitivity": {"fine_charge": {
        "apply": True, "event_replay": True, "models": ["fusion_global"],
    }}},
    objective="cost", pareto=True,
)
```

CLI 可通过 `--slo-scope per_seed` 覆盖流量 JSON。以下示例沿用单个种子的 Qwen 对照文件，在 JSON 的 `seeds` 填入多个不同整数即可比较两种筛选口径。

```bash
ifsim search examples/models/qwen3.8-27b --device b200 --cards 3 --batches 2 --prompt 512 --output 4 --traffic examples/serving/role-traffic.json --pd examples/serving/role-pd.json --prefix-cache examples/serving/role-cache.json --pool-policies examples/serving/mpc-policies.json --objective cost --limit 10 --slo-scope per_seed --min-task-goodput 55 --max-ttft-ms 150 --max-tpot-ms 80
```

`metrics.runs` 保留每个种子的延迟分布、有效吞吐和单位成本。`metrics.search_metrics` 是搜索实际采用的统计，顶层 `metrics.latency_ms` 仍保留合并样本。开放流量可设置 `min_task_goodput`、`min_task_success`、`max_task_ms`、`max_task_p95_ms`、`max_task_p99_ms`，成本上限 `max_cost_per_task` 与 `max_cost_per_request` 二选一。

[搜索源码](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/planner/optimization.py)
