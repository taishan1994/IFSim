# Continuous Batching 与抢占

如需加入多租户排队、过载保护与弹性部署，参见[开放流量、弹性部署与可持续 QPS](traffic.md)。

用完整工作流作为闭环并发单位，参见[Agent 随机仿真与尾延迟搜索](agent-mc.md)。

包含工具调用和截断历史的请求图，参见[Agent DAG 与任务级联合搜索](agent-dag.md)。

要按父请求完成时间释放工具调用或后续对话，参见[缓存链路仲裁与 Agent 多轮复用](cache-fabric.md)。

令请求携带 token ID，在到达时动态匹配已完成的前缀，参阅[多级缓存回放](prefix-cache.md)。

Prefill 独立成池时，支持[按 EP 位置动态补位和跨池路由](pd-resources.md)。

P、D 使用独立设备池时，参阅[跨池异步传输与 Decode 持续补位](pd.md)。

设置 [动态分块目标](dynamic.md) 后，Planner 优先保证驻留 Decode 的输出间隔。本页的固定分块例子不设置该参数。

同一张卡上，长请求正在生成，短请求随后到达。短请求何时能拿到首个 Token？它会让长请求多等多久？IFSim 1.5 用一条给定的到达轨迹逐轮重放。每轮根据实际入选请求重新计算算子耗时，耗时又决定下一轮开始时有哪些请求已经到达。

[![B200 四请求时间线及第七轮算子耗时推导](continuous-b200.png)](continuous-b200.png)

图中横轴按实际理论耗时缩放。沿第 7 轮向下看，A 和 B 共处理 260 行，仅输出 2 个 Token。第 7 轮所有算子合计用时 7.847 ms，调度器据此确定第 8 轮开始时刻。可在安装 IFSim、Pillow 和微软雅黑字体后运行 `python examples/models/qwen3.8-27b/draw_continuous.py` 重新生成此图。

[逐算子拆解第 7 轮](round7.md)列出了 A 和 B 的独立状态、共享投影维度、每次计算和访存时间，以及分开执行的对照结果。

## 单卡 B200 案例

Qwen3.8-27B，BF16 权重与缓存，单副本 2 个槽位，每轮最多 768 行，每请求 Prefill 最多 512 行，KV 页长 16，GDN 内部块长 64，每卡预留 2 GiB。仓库中的 `examples/models/qwen3.8-27b/arrivals.json` 如下。

```json
[
  {"id": "A", "prompt": 1024, "output": 10},
  {"id": "B", "prompt": 256, "output": 6, "arrival_ms": 2},
  {"id": "C", "prompt": 64, "output": 2, "arrival_ms": 39, "priority": 2},
  {"id": "D", "prompt": 513, "output": 3, "arrival_ms": 42}
]
```

在仓库根目录运行下面的命令。把 `priority` 换成 `fcfs` 即可复现先到先服务的对照组。

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --batch 2 --requests examples/models/qwen3.8-27b/arrivals.json --prefill-chunk-size 512 --max-num-batched-tokens 768 --block 16 --scheduling-policy priority
```

| 理论指标 | 先到先服务 | 优先级抢占 |
|---|---:|---:|
| C 的 TTFT（ms） | 33.35 | 13.09 |
| B 的 TPOT（ms） | 6.76 | 9.73 |
| 全部 17 个输出间隔的最大值（ms） | 12.87 | 21.61 |
| 重算 Token | 0 | 258 |
| 从首次到达到全部结束（ms） | 112.15 | 113.24 |
| 输出吞吐（tok/s） | 187.25 | 185.45 |

**C 早了约 20.26 ms 拿到首个 Token，代价主要由 B 承担。** C 在第 4 轮执行期间到达，等到 45.08 ms 才能抢占 B。B 已经输出 3 个 Token，缓存包含 256 行提示和前 2 个输出。C 结束后，B 需要重算 258 行，再处理第 3 个输出，才能产生第 4 个输出。同轮 A 正常解码，合计 260 行。B 结束后，D 立即补位。

### 优先级调度时间线

下表由构建脚本调用 Planner 生成。等待队列记录轮首调度后的状态，完成列记录轮末事件。页数是本轮写入后、释放前的总量。

<!-- continuous-table -->

## 到达方式

默认按轨迹中的到达时间重放。设置 `closed_loop=True` 或 `--closed-loop` 时，每副本初始提交 `Plan.batch` 条请求，每完成一条立即补一条，直至用完请求列表。此模式要求输入的 `arrival_ms` 为零或省略，实际到达时间由完成事件决定。可参阅[并发搜索案例](search.md)。

## 调度规则

1. 请求用非空唯一字符串 `id` 标识。`prompt` 和 `output` 都是正整数，合计不能超过上下文上限。`arrival_ms` 是从同一时间原点起算的非负毫秒数，默认 0。`priority` 为整数，默认 0。
2. 每个 DP 副本有独立时钟。按到达时间稳定排序后轮询分配给各副本。空闲时跳到下一次到达。执行中的轮次不可打断。恰好在轮末到达的请求可参加下一轮。
3. `fcfs` 按到达时间排序。`priority` 优先选择数值大的请求，同优先级按到达时间，再按文件顺序。抢占后保留原到达时间。没有优先级老化，高优先级持续到达可能推迟低优先级请求。
4. `Plan.batch` 或 `--batch` 是每副本并发上限，默认 1。取前若干请求，每条至少分配一行，Decode 每条仅需一行。剩余行按排序依次分配给 Prefill，受单请求块长和全轮 Token 预算约束。每副本每轮默认预算为 16384，Prefill 和 Decode 共用。未设置单请求块长时仍受此预算限制。Python 显式传入 `max_num_batched_tokens=None` 可取消额外的全轮上限。
5. 先检查页数和各 PP 阶段的设备容量。超限就把实际分出的额外行数减半并重试。只剩每条一行仍超限时，从尾部移出一个请求，再尝试分配。该启发式可能留下未用预算。连队首单行也无法执行时，固定方案报错，搜索跳过该方案。
6. 轮末同时提交输出，达到目标的请求立即释放缓存和槽位，下一轮重新选人。进入等待队列的请求不占用设备缓存。

## 从请求状态到算子

设请求 i 的输入长为 P，已发出 y 个输出，当前缓存中有 h 行。下一次产生新输出还需要处理 P + y − h 行。设 C 为单请求块长，B 为全轮预算，q 为本轮实际输入行数。

$$
1 \le q_i \le \min(C,P_i+y_i-h_i),\qquad M=\sum_i q_i \le B
$$

仅当 h + q = P + y 时才计算这一行的 LM Head 并发出一个新 Token。第一个 Token 在最后一个 Prefill 块的末尾产生。未被抢占时，生成 O 个 Token 总计处理 P + O − 1 行。整条轨迹应满足下面的守恒式，R 为已处理过又重新计算的行数。

$$
\sum_r M_r = \sum_i (P_i + O_i - 1 + R_i)
$$

- **共享计算**。Embedding、逐行投影、FFN、归一化和 TP 通信使用 M。普通线性层计算量为 2MKN，同轮只计一次该矩阵的权重读取。LM Head 的 M 取本轮发出输出的请求数。量化打包、转换、KV 分组和拓扑参数沿用[通用精度模型](precision.md)。
- **注意力**。按实际历史长度、输入行数和阶段分组计算，不把不同请求拼成一条序列。全注意力 Prefill 的因果对数为下式。滑窗截断、Decode 读历史和写当前行沿用[注意力算子](kernels/attention.md)。

$$
N_{pairs}=\sum_{i\in prefill}\left(q_i h_i+\frac{q_i(q_i+1)}{2}\right)
$$

- **GDN**。每条 Prefill 单独向上对齐到 GDN 内部块长，历史非空时读取递归状态和卷积缓冲。正常 Decode 走单步递归。混合轮同时计入两条路径。
- **MLA 与 DSA**。Prefill 的 KV 上投影按各自历史与新行之和重建，Decode 使用吸收投影。索引打分和稀疏上限按请求计算。同形状的投影合并行数。
- **时间推进**。每个算子使用现有 Roofline 和通信模型。各形状组与各阶段串行累加，轮末时刻等于轮首加上所有算子的毫秒数。可在 `timeline[].ops_ms` 检查各算子，在 `work` 查看 FLOPs、HBM、历史读取量和转换开销。

## 缓存、抢占与恢复

页长为 L，窗口为 W，全注意力取无限窗口。每请求单独向上取整。逻辑页横跨本阶段所有 KV 层，先求页数，再乘本阶段的 KV 层数、页长和每行字节数。

$$
N_{pages}=\sum_i\left\lceil\frac{\min(h_i+q_i,W)}{L}\right\rceil
$$

每阶段分别加上权重、活动请求的 GDN 常驻状态、激活和量化工作区、预留显存。最大阶段必须装得下。`--max-cache-pages` 可进一步限制每副本的逻辑页数，方便在大显存卡上构造压力情景。例如两个输入 4、输出 4 的请求，页长 4、总共 2 页。首轮各占 1 页，下一轮两者都需要第 2 页，此时只能让一条继续。

| 策略 | 行为 |
|---|---|
| `--preemption recompute`（默认） | 高优先级挤出或容量不足时释放受害者全部 KV、卷积与递归状态，保留已发 Token 和历史进度最高点。恢复从零重建，不重复发送已发 Token。 |
| `--preemption none` | 运行中的请求先选，按 P + O − 1 预留最终 KV 页。其他请求等待，优先级仅决定候补顺序。若运行批次连最小工作区也无法满足则报告不可行。 |

每次处理前记录历史最高进度 H。本轮重算量为 min(q, H − h)，随后更新 H 为 max(H, h + q)。重复被抢占时，每次重做的行都计费。`pages` 表示当前使用量，`reserved_pages` 表示容量核算量。`peak_stage` 为本轮峰值阶段的字节明细，包含预留量。

## 统计与搜索

```python
import json
from pathlib import Path
from ifsim import DEVICES, Model, Plan, analyze, predict, search

root = Path("examples/models/qwen3.8-27b")
model = Model.from_hf(root)
trace = json.loads((root / "arrivals.json").read_text())
opts = dict(device=DEVICES["b200"], requests=trace, scheduling_policy="priority",
            block=16, max_num_batched_tokens=768)
result = predict(model, Plan(batch=2), prefill_chunk_size=512, **opts)
print(result.metrics, result.requests)
report = analyze(model, Plan(batch=2), prefill_chunk_size=512, **opts)
candidates = search(model, 1, batches=[1, 2, 4], chunk_sizes=[256, 512],
                    objective="latency", **opts)
print(candidates[0].plan, candidates[0].metrics["latency_ms"])
```

| 字段 | 计算口径 |
|---|---|
| `queue_ms` / `wait_ms` | 首次开始减到达时间 / 首次排队加每次被抢占到重新入选的等待。重算属于执行时间。 |
| `ttft_ms` | 首次输出时刻减到达时间，含排队。 |
| `tpot_ms` | 末次与首次输出时刻之差除以输出数减一。只输出一个时为 null，不参加平均。 |
| `latency_ms` | 末次输出时刻减到达时间。 |
| `metrics.itl_ms` | 汇总每条请求相邻两次输出的全部间隔，包含抢占造成的停顿。 |
| `mixed_max_ms` | 同时含 Decode 和 Prefill 的最长单轮耗时，无法覆盖跨多轮的抢占停顿。 |
| `output_tps` | 所有实际输出数乘 1000，除以最晚结束至最早到达之间的毫秒数，包含中途空闲。 |

各分布使用最近秩法，升序第 ceil(p × n) 个样本为分位数。样本少时 P99 常等于最大值。顶层 TTFT 和 TPOT 是请求等权均值。搜索的 `--max-ttft-ms` 和 `--max-tpot-ms` 约束这两个均值。`--max-mixed-ms` 约束混合轮。默认按吞吐降序，`--objective latency` 按平均端到端延迟升序。

CLI 的 `predict` 和 `search` 在传入 `--requests` 后输出 JSON 数组。`analyze` 返回 `prediction` 和模型参数。请求列表决定输入输出长度，静态的 `prompt`、`output` 不参与计算。仅支持每次生成保留最后一行 logits，不能同时配置静态背景批次、前缀命中或共享。动态模式逐轮计算，无需打开 `--exact-decode`。

## 适用边界

这是有限轨迹的纯理论重放。[上下文并行](context-parallel.md)支持逐轮选择布局和 Chunk 上限。可启用[输出长度预测与 KV 跨卡迁移](kv-migration.md)，让调度器只看到已完成请求的长度和当前生成进度。支持 TP、串行 PP 和独立 DP，MoE 的[多 EP 回放](ep-continuous.md)在每个 DP 副本内按轮同步，按源卡独立限制并发、token 和 KV 页。[跨 DP 调度](dp-migration.md)支持跨副本迁移及异步复制。当前未模拟 CPU 换出、调度器耗时、采样、网络请求延迟和真实内核利用率。长轨迹的逐轮报告会增加内存开销。结果适合比较同一轨迹下的调度选择，线上尾延迟仍需用真实负载验证。
