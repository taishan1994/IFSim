# 多 EP 持续批处理、动态专家负载与跨卡调度

**默认情况下，一个请求有固定的 KV 所属卡，每个 token 却可以交给不同卡上的专家计算。** IFSim 先决定请求在哪个 EP 源端执行注意力，再根据本轮查询数和热点位置生成路由矩阵。各源端的 Prefill 和 Decode 可以混合执行，整组在同一时间完成本轮。

例如 TP=2、EP=4 时，8 张 GPU 组成 4 个源端，每个源端由 2 张 TP 卡共同执行。后文的源卡编号指 EP rank，显存以单张 GPU 为单位。DP 副本各自维护独立的队列和时钟。

## 1. 运行一个可复算案例

在仓库根目录执行。输入 `examples/models/deepseek-v32/ep-arrivals.json` 有 12 个请求，输入长度 48 到 1024，输出长度 4 到 8，到达时间 0 到 7 ms。采用示例 DeepSeek-V3.2 配置、FP8 线性层、BF16 KV 和硬件感知 Roofline。

```python
import json
from pathlib import Path
from ifsim import DEVICES, Model, MoEConfig, Plan, predict

root = Path("examples/models/deepseek-v32")
model = Model.from_hf(root)
trace = json.loads((root/"ep-arrivals.json").read_text(encoding="utf-8"))
cfg = MoEConfig(placement="striped", chunks=2, overlap=1,
                hot_schedule=(0, .25, .75, 1, .5, .25), hot_stride=64)
opts = dict(device=DEVICES["b200"], requests=trace, quant="fp8", block=16,
            max_num_batched_tokens=256, prefill_chunk_size=128,
            performance_model="hardware_aware", attention_backend="split_kv",
            kv_splits=4, dsa_layout="recent", dsa_fusion=16, moe=cfg)
r = predict(model, Plan(tp=2, ep=4, batch=2), ep_policy="least_loaded", **opts)
print(r.elapsed_ms, r.output_tps, r.metrics["ep"])
for row in r.timeline:
    print(row["ep"]["step"], row["ep"]["source_tokens"], row["ep"]["rank_assignments"])
```

`requests` 与 EP>1 同时使用时自动启用[分组 MoE](moe-pipeline.md)。显式指定 `MoEConfig` 可以改变热点、专家放置、流水微批与重叠。静态同长度批量仍保留原路径。`hot_schedule` 和 `hot_stride` 需要请求轨迹。

## 2. 跨卡分配请求

每个 DP 副本先按到达顺序接收轮询分给它的请求。每轮开始接纳已到达的请求，按 [FCFS、优先级和时限](continuous.md)排序后在 EP 源卡之间选择。

| `ep_policy` | 何时分配 | 如何选卡 |
| --- | --- | --- |
| `round_robin` | 按副本内到达序号预分配 | 请求序号 mod EP |
| `least_loaded` 默认 | 每轮重新考虑尚未开始的请求 | 优先有空位的源卡，再按剩余行数、队列长度、卡号选择 |

一张卡的预计剩余工作量用未处理的输入与反馈行之和近似。最后一个输出不会再次输入模型。h 为当前仍在缓存中的上下文行数。

$$
L_r=\sum_{j\in Q_r}(\mathrm{prompt}_j+\mathrm{output}_j-1-h_j)
$$

默认使用轨迹中的完整输出长度，首次执行后固定在原 EP 源端。暂停保留 KV，抢占后在原卡重算。启用[预测调度与 KV 迁移](kv-migration.md)后，负载按预测长度计算，已开始的请求也可以在轮间更换 EP 源端。

- `Plan.batch`、`max_num_batched_tokens`、`max_cache_pages` 按每个源端分别限制。示例中每源端最多 2 个并发请求、256 个本轮 token，整组最多 8 个并发请求。单个请求每次 Prefill 最多前进 128 行。
- `closed_loop=True` 时每副本最多保有 batch × EP 个未完成请求，完成后再补位。开放到达按轨迹时间入队，轮次中途到达的请求等下一轮。
- 本地没有请求的卡仍可能接收其他卡发来的专家任务。KV 页数、专家收发缓冲、转换临时空间和 PP 各阶段权重均参与容量检查。`peak_bytes` 取所有轮次、源卡及阶段的最高值。

## 3. 不等长 EP 路由如何计算

令 P 为 EP 数，Tᵣ 为源端 r 本轮所有查询行之和，包括重算行。K 为每 token 激活的路由专家数。序列到达、请求结束和动态分块都会改变向量 T。整组一层一轮的分配总量为

$$
A=K\sum_{r=0}^{P-1}T_r
$$

微批数 C 取配置值与最大 Tᵣ 中较小者。第 j 个微批中，源端 r 送出的 token 数为

$$
n_{r,j}=\lfloor(j+1)T_r/C\rfloor-\lfloor jT_r/C\rfloor
$$

允许单个源端在某个微批为零。用前面所有源端的 T 之和作为本源端的全局起始编号，微批使用相同的编号区间切分。改变微批数不会凭空增删 token 或改变整轮路由。若 F 为分配矩阵，则行和等于该源端送出的分配数，列和等于目的卡的接收数。

$$
\sum_d F_{r,d}=KT_r,\qquad R_d=\sum_r F_{r,d},\qquad \rho=P\max_d R_d/A
$$

ρ 是本轮专家接收量的峰均比。1 表示各卡接收量相同，P 表示所有工作集中到一张卡。`work.moe_max_imbalance` 则取各微批峰均比的最大值。两个指标的统计范围不同。

### 动态热点

| Python 字段 | CLI | 行为 |
| --- | --- | --- |
| `hot_fraction` | `--moe-hot-fraction` | 没有时间序列时采用固定比例 |
| `hot_schedule` | `--moe-hot-schedule` | 每个 DP 副本从第 0 轮开始取值，用完沿用末项 |
| `hot_stride` | `--moe-hot-stride` | 每轮将热点专家起点平移的编号数，默认 0 |
| `placement` | `--moe-placement` | contiguous 连续放置，striped 交错放置 |

第 s 轮的热点起点为 (s × hot_stride) mod E，连续取 K 个不同编号，超出专家总数 E 时回绕。强制命中比例作用于 token，普通 token 仍可能选中热点。候选试算不推进轮次。每次完成一轮后才前移热点，同一轮的路由层共用这组假设。

### 手算第 4 轮

将示例中的放置方式改成 `contiguous`，保持 `least_loaded`。第 4 轮即 `step=3`，窗口起点为 192，热点比例 100%。256 个专家按每卡 64 个连续放置，专家 192 至 199 全部位于 EP rank 3。

| EP 源端 | 本轮 token | 发往 rank 3 的分配 | 本轮已用 KV 页 |
| ---: | ---: | ---: | ---: |
| 0 | 129 | 1032 | 38 |
| 1 | 129 | 1032 | 29 |
| 2 | 2 | 16 | 22 |
| 3 | 2 | 16 | 11 |

一层共 262 × 8 = 2096 条分配。其中 rank 3 本地有 16 条，其余 2080 条需要跨卡传输。接收向量为 [0,0,0,2096]，峰均比为 4。此时提供最多本地查询的卡与承担最多专家任务的卡不同。若保持相同的输入向量，把专家交错放置，每个目的端各承接 524 条。

## 4. 轮次耗时与双时限

各源端按自己的长度、KV 历史和 logits 行数计算注意力与本地算子。整组路由表用于逐微批估算最慢专家卡、Dispatch、Combine 与可隐藏通信。所有源端路径共用同一份专家成本。设 tᵣ 为本地路径的独立耗时，G 为全组共有的专家路径耗时，则

$$
t_{\mathrm{round}}=\max_{r:T_r>0}(t_r+G)
$$

这是按完整源端路径取最大值的同步近似，未逐层模拟不同卡切换为最慢卡的额外等待。`source_ms` 已含共有成本，无本地请求的源端显示 0，它的专家工作已在 G 中计价。轮次时长与 `ops_ms` 取同一条关键路径，不能将各源端的时间再相加。

1. 各源端先按本地预算、页池和已到期请求生成候选，再汇总候选，重算整组路由与显存。容量不足时先缩减 Prefill 行数，再尝试减少并发。
2. 根据已有 Decode 的上一 token 输出时间，计算最紧的剩余 TPOT 预算。组内其他源端的长 Prefill 也可能触发缩块。TTFT 保护优先保留最早到期的新请求，本地后续分块采用当前热点和单请求预测。
3. 超预算时对其他查询的行数上限做试算，优先保留 Decode。没有满足预算的选项时记录超时并继续推进。整数路由、Tile 和 Wave 会造成非单调耗时，搜索属于启发式方法。
4. 本轮所有发出 token 的请求用同一结束时刻结算。TTFT 从真实到达开始，TPOT 按首尾输出间隔计算，TPOT 约束逐间隔核对，包含暂停和重算等待。

## 5. 8 张 B200 的调度对照

运行 `python examples/models/deepseek-v32/ep_continuous.py`，生成 `b200-ep-summary.csv` 和 `b200-ep-rounds.csv`。下表固定 TP=2、EP=4、每源端 2 个槽位。flat 采用零强制热点，moving 使用上文的时序和步长。吞吐按 67 个输出 token 除以从首个请求到达到最后完成的时间计算。

| 热点 | 专家放置 | 请求分配 | 轮数 | 平均 TTFT ms | 平均 TPOT ms | P95 单次间隔 ms | 输出 tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| flat | 连续 | 轮询 | 25 | 133.21 | 21.87 | 31.20 | 157.39 |
| flat | 交错 | 轮询 | 25 | 131.62 | 20.86 | 31.18 | 166.46 |
| moving | 连续 | 轮询 | 25 | 126.58 | 19.79 | 31.73 | 162.69 |
| moving | 交错 | 轮询 | 25 | 121.63 | 18.11 | 31.18 | 175.16 |
| flat | 连续 | 剩余工作量 | 15 | 121.14 | 21.84 | 29.47 | 228.81 |
| flat | 交错 | 剩余工作量 | 15 | 120.98 | 20.57 | 29.46 | 246.83 |
| moving | 连续 | 剩余工作量 | 15 | 116.08 | 19.58 | 30.83 | 245.05 |
| moving | 交错 | 剩余工作量 | 15 | 105.84 | 16.36 | 29.46 | 278.58 |

本轨迹故意交替设置长短请求。轮询把编号相隔 4 的多个长请求分给同一源端，形成排队。工作量策略允许未开始的请求在下一轮重新选卡。最后一行情景总耗时为 240.50 ms，四个源端分别处理 1183、943、587、798 行。整组 58 层路由专家累计接收 3511 × 8 × 58 = 1629104 条分配，分到各端均为 407276 条。

这些都是理论情景。可另行启用[跨副本迁移和异步复制](dp-migration.md)。跨 DP 复制可进一步启用[带宽共享与计算争用](concurrent-migration.md)。真实路由相关性和调度器运行时间未建模。平均 TPOT 小于 30 ms 也不能证明每个间隔都满足 30 ms 约束。

## 6. Planner 搜索与结果核对

```bash
ifsim search examples/models/deepseek-v32 --device b200 --cards 8 --batches 2 --requests examples/models/deepseek-v32/ep-arrivals.json --ep-policies round_robin least_loaded --quant fp8 --max-num-batched-tokens 256 --prefill-chunk-size 128 --block 16 --performance-model hardware_aware --attention-backend split_kv --kv-splits 4 --dsa-layout recent --dsa-fusion 16 --moe-placement striped --moe-chunks 2 --moe-overlap 1 --moe-hot-schedule 0 .25 .75 1 .5 .25 --moe-hot-stride 64 --limit 3
```

- 固定策略用 `ep_policy` 或 `--ep-policy`。搜索使用 `ep_policies` 或 `--ep-policies`，还可联合搜索专家放置、微批和并行方案。用 `ep_sizes=[2,4]` 或 `--ep-sizes 2 4` 限制候选 EP 规模。联合搜索 EP=1 与多 EP 时统一使用分组 MoE，EP=1 只保留一个等价策略。跨方案比较时注意每副本槽位总数可能变化。
- `sensitivity` 支持 `ep_policy`、`moe_hot_schedule`、`moe_hot_stride`。使用 `target_ttft_ms` 和 `target_tpot_ms` 时，`search` 只保留通过全部指定时限的配置。
- `requests[].replica` 与 `ep_rank` 标识请求归属。`timeline[].ep` 给出源端 token 数、各卡页数、峰值显存、关键源端和热点。`source_decisions` 为局部候选，`chunk_decision` 为组内联动结果。
- `ep.stages[]` 的 `flow` 为单层单微批矩阵，`rank_rows` 为接收行数，`critical_rank` 为专家计算最慢卡。按 `layers` 乘层数再累加即可得到当轮 `ep.rank_assignments`。逐轮 CSV 中的 `received` 保留单层口径。
- `metrics.ep` 汇总源端处理行数、专家分配、跨卡分配、隐藏与可见通信。若有多个 DP 副本，按同一 EP 编号累加，通信累计量不能作为全局墙钟时间。
