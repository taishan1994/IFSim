# 动态 Chunk Size 与 TPOT 约束调度

如需同时控制排队和首次输出等待，参阅 [TTFT 与 TPOT 双约束调度](dual-slo.md)。

在[四请求案例](continuous.md)里，固定块长 512 时，请求平均 TPOT 为 7.69 ms，但最慢的一次输出间隔达到 21.61 ms。平均值会掩盖用户等下一枚 Token 的停顿。IFSim 1.6 新增 `target_tpot_ms`，用每个相邻输出间隔作为调度目标。设置 8 ms 后，同一轨迹的 17 个间隔全部达标，最长为 7.99825 ms。代价是高优先级请求 C 的首 Token 等待从 13.09 ms 增至 33.35 ms。

## 复现实验

配置为 Qwen3.8-27B 单卡 B200、BF16、两个槽位、KV 每页 16 行、每请求分块上限 512、每轮合计上限 768。GDN 内部块长仍为 64。运行下列命令可获得逐轮 JSON。

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --batch 2 --requests examples/models/qwen3.8-27b/arrivals.json --prefill-chunk-size 512 --max-num-batched-tokens 768 --block 16 --scheduling-policy priority --target-tpot-ms 8
```

不传 `--target-tpot-ms` 时沿用原调度策略。传入时必须提供请求轨迹，目标值必须是正有限数。所有请求使用相同的目标。下面的扫参结果由 `python examples/models/qwen3.8-27b/dynamic_chunks.py` 生成，完整精度保存在同目录的 `b200-dynamic.csv`。

| 策略 | D 的分块 | C 首 Token ms | D 首 Token ms | 平均 TPOT ms | 最长间隔 ms | 超限次数 / 17 | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 固定，优先级 | 512 + 1 | 13.09 | 57.83 | 7.692 | 21.607 | 未设目标 | 185.45 |
| 固定，FCFS | 512 + 1 | 33.35 | 56.74 | 6.919 | 12.873 | 未设目标 | 187.25 |
| 动态，6 ms | 512 + 1 | 67.56 | 77.96 | 6.724 | 6.756 | 17 | 157.45 |
| 动态，7 ms | 62 + 451 | 40.10 | 62.19 | 6.756 | 6.997 | 0 | 178.57 |
| 动态，8 ms | 294 + 219 | 33.35 | 52.80 | 6.810 | 7.998 | 0 | 194.07 |
| 动态，10 ms | 393 + 120 | 33.35 | 54.36 | 6.853 | 9.981 | 0 | 191.31 |
| 动态，13 ms | 512 + 1 | 33.35 | 56.74 | 6.919 | 12.873 | 0 | 187.25 |

动态模式优先保护驻留的 Decode，再恢复有输出历史的请求，最后接纳新 Prefill。同组内沿用 FCFS 或优先级排序。禁止抢占时，已驻留请求优先保留槽位。C 在 39 ms 到达，到 45.08 ms 的调度边界仍无法挤出 B，需要等 B 结束。固定 FCFS 对照组在这条轨迹上具有相同的入场顺序，可用于分辨分块变化和优先级变化的影响。固定优先级示例中的[第 7 轮](round7.md)只属于原策略。

## 第 10 轮为什么选 294 行

8 ms 目标下，第 10 轮在约 79.11 ms 开始。A 的历史长度是 1031，正好要做下一次 Decode。D 等待处理 513 行提示词。A 占用一行后，本轮能尝试给 D 的最大块长为 min(513, 512, 768 − 1) = 512。D 在本轮不会产生首个输出，LM Head 只需要 A 的一行。

| D 输入行数 q | 共同投影 M | GDN 块数 | 理论轮耗时 ms | 是否满足 8 ms |
|---:|---:|---:|---:|---|
| 512 | 513 | 8 | 12.872859 | 否 |
| 295 | 296 | 5 | 8.002565 | 否 |
| **294** | **295** | **5** | **7.998250** | **是** |

调度器选择 294。下一轮 D 只剩 219 行，A 同时继续解码。D 首次输出和 A 本轮输出都需要经过 LM Head，因此下一轮会重新计算各算子。可用原有静态混合批次独立核对上表。

```python
from ifsim import DEVICES, Model, predict

m = Model.from_hf("examples/models/qwen3.8-27b")
for q in (512, 295, 294):
    r = predict(m, device=DEVICES["b200"], prompt=513, output=1,
                prefill_chunk_size=q, decode_batch=1, decode_history=1031)
    print(q, r.chunk_report[0]["ms"])
```

## 从算子公式推到可用行数

### 1. 计算剩余时间

设目标间隔为 S，当前轮起点为 t，请求 i 上次输出时刻为 uᵢ。对本轮入选、能正常执行单步 Decode 的集合 D，允许的执行时间为

$$
R=\min_{i\in D}(u_i+S-t)
$$

连续服务时 R 通常等于 S。已经被抢占的请求可能还需要数轮恢复，调度器记录它们的剩余时间，并在真正输出时核算完整间隔。恢复中的请求不参与上述最小值。没有正常 Decode 时，优先使 Prefill 和重算取得进展。首 Token 前的等待由 TTFT 描述。

### 2. 对整轮估时

设每个 Prefill 请求分配 qᵢ 行，Decode 数量为 d，则合并行数 M = d + Σqᵢ。共享线性层的 BF16 时间为

$$
T_{gemm}(M)=\max\left(\frac{2MKN}{P},\frac{2(KN+MK+MN)}{W}\right)
$$

其中 P 为计算峰值，W 为带宽。令两项相等，分母为正时得到跨越访存瓶颈的临界行数

$$
M_* = \frac{PKN}{WKN-P(K+N)}
$$

B200 的 Gate + Up 取 K = 5120、N = 34816、P = 2250 TFLOP/s、W = 7.7 TB/s，得到约 312.68 行。本轮实际只能用 295 行。单个 GEMM 的临界点无法代表整轮时延，还要加上注意力、递归、归一化和输出投影等。

每个候选都经 Planner 的同一条计算路径。共享矩阵按总行数计算，注意力按每请求历史计算，GDN 按内部块长向上取整，LM Head 仅计发出输出的位置。量化和跨卡通信沿用原配置。对各算子分别取计算与访存时间的较大者，串行累加并计入通信。

### 3. 求最大可行分块

固定候选请求及顺序后，在以下约束下尽量增加本轮 Prefill 行数。

$$
\max \sum_i q_i,\quad 1\le q_i\le\min(C,L_i),\quad
d+\sum_i q_i\le B,\quad T_{round}\le R
$$

C 为每请求上限，Lᵢ 为剩余输入，B 为整轮 Token 上限。还需满足逻辑 KV 页上限及各 PP 阶段设备容量。

1. 先保证每个入选请求一行。额外行按队列顺序分配到各自上限。容量放不下时缩小预算，仍不可行则按原抢占规则移出队尾。
2. 计算仅受容量和行数约束的候选。若超时，在同一请求顺序下对额外行数做整数二分，保留实际估时达标的最大候选。试算不推进时钟，不提交缓存，重复候选复用本轮结果。
3. 连每条一行都超时，则从尾部逐个暂缓 Prefill，再求解。已有缓存的暂停请求继续占用 KV 页、GDN 状态和槽位，等待计入 `wait_ms`，恢复时无需重算。容量抢占会释放缓存，仍然需要重算。
4. 仅 Decode 也超时时继续生成并记录超限。调度器不会为了让报表达标而丢弃输出。所有相邻输出间隔均以真实模拟时间戳核对。

二分依赖固定分配顺序下开销随行数非递减的假设，允许台阶。固定参与请求数时约需对数次试算。策略先保留更多请求再扩大分块，没有穷举所有请求组合或预测未来到达。每轮取最大可行块不能保证全程吞吐最高。

## 接入 Planner 和读取报告

```python
import json
from pathlib import Path
from ifsim import DEVICES, Model, Plan, analyze, predict, search

root = Path("examples/models/qwen3.8-27b")
m = Model.from_hf(root)
opts = dict(device=DEVICES["b200"], block=16, scheduling_policy="priority",
            requests=json.loads((root / "arrivals.json").read_text()),
            max_num_batched_tokens=768, target_tpot_ms=8)
r = predict(m, Plan(batch=2), prefill_chunk_size=512, **opts)
print(r.tpot_slo)
print(r.timeline[9]["chunk_decision"])
report = analyze(m, Plan(batch=2), prefill_chunk_size=512, **opts)
plans = search(m, 1, batches=[1, 2, 4], chunk_sizes=[256, 512], **opts)
for plan in plans:
    print(plan.plan.batch, plan.prefill_chunk_size, plan.output_tps)
```

| 参数 | 作用 |
|---|---|
| `target_tpot_ms` | 启用动态调度。predict 和 analyze 返回完整轨迹，search 排除任何实际间隔超限的方案。 |
| `max_tpot_ms` | 仅搜索，限制请求等权平均 TPOT。不会单独触发动态调度。 |
| `max_mixed_ms` | 仅搜索，限制混合轮耗时，无法覆盖抢占引入的跨轮间隔。 |
| `chunk_sizes` | 搜索不同的每请求分块上限。每个候选在运行中仍能缩小实际分块。 |

`timeline[].chunk_decision` 给出未施加时间限制时的行数和时间、剩余预算、试算次数、实际 Prefill 和 Decode 行数及暂停列表。各请求的实际分块见 `lanes[].query`。动作有纯 Prefill（prefill）、直接通过（within_budget）、缩小或减少参与请求（shrink）、暂缓全部 Prefill（decode_only）和纯解码超时（decode_overrun）。

`missed_intervals_ms` 按输出轮次列出超限请求及其完整间隔。请求明细的 `missed_intervals` 汇总次数。顶层 `tpot_slo` 给出目标、间隔总数、超限数、达标率和动作计数。只输出一个 Token 的请求没有间隔。全部请求均无间隔时达标率为 null，搜索不因该约束排除方案。`fits` 仅表示容量可行。时间比较允许 10⁻⁹ ms 的浮点误差。

[多 EP 回放](ep-continuous.md)先生成各源卡候选，再以组内统一耗时校验。全部数值来自理论模拟，未计入候选试算耗时、采样、内核启动和真实 GPU 利用率。线上服务仍需为这些开销预留余量。
