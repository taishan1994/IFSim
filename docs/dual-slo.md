# TTFT 与 TPOT 双约束调度

如需按到达请求计算达标率，并检查积压增长，参见[开放流量、弹性部署与可持续 QPS](traffic.md)。

同时约束任务尾延迟和达标率，参见[Agent 随机仿真与尾延迟搜索](agent-mc.md)。

将单轮 TTFT 和 TPOT 约束扩展到整条工作流，参见[Agent DAG 与任务级联合搜索](agent-dag.md)。

要用请求级 TTFT 预算调整预取队列，参见[缓存链路仲裁与 Agent 多轮复用](cache-fabric.md)。

在允许部分请求超时的场景，使用[有效吞吐](pd-resources.md)只统计同时满足两项约束的请求所产生的输出。

跨池部署另见[异构 PD 双约束搜索](pd.md)。首个输出间隔包含剩余 KV 传输和 Decode 排队。

一个混合批次可能满足所有 Decode 请求的间隔目标，却让刚入场的请求错过首 Token。IFSim 1.7 在[动态分块](dynamic.md)上加入 `target_ttft_ms`，从请求到达时开始计时。每轮先给正在生成的请求保留时间，再检查最早到期的输入需要留多少时间才能完成。

## B200 上的三请求反例

沿用 Qwen3.8-27B，单张 B200、BF16、3 个槽位、每请求上限 512 行、每轮上限 768 行、每页 16 行。轨迹位于 `examples/models/qwen3.8-27b/deadlines.json`。

| 请求 | 到达 ms | 输入 | 输出 | 首 Token 截止时刻 ms |
|---|---:|---:|---:|---:|
| A | 0 | 512 | 5 | 19.5 |
| B | 1 | 32 | 2 | 20.5 |
| C | 12 | 256 | 3 | 31.5 |

目标是每条请求的 TTFT 不超过 19.5 ms，且每两个相邻输出的间隔都不超过 8 ms。只启用 8 ms 约束时，B 的 TTFT 达到 19.78774 ms。再启用首 Token 约束后，调度器保留 B 的全部 32 行，把 C 的输入拆为 189 和 67 行。

| 轮次 | 处理的行 | 开始 ms | 耗时 ms | 轮末输出 |
|---|---|---:|---:|---|
| 1 | A × 512 | 0 | 12.79903 | A 第 1 个 |
| 2 | A × 1、B × 32、C × 189 | 12.79903 | 7.69952 | A 第 2 个、B 第 1 个 |
| 3 | A × 1、B × 1、C × 67 | 20.49855 | 7.08099 | A 第 3 个、B 第 2 个、C 第 1 个 |

第 2 轮的 A 还有 8 ms。B 已经排队 11.79903 ms，剩余 19.5 − 11.79903 = **7.70097 ms**。C 还有 18.70097 ms。B 的首 Token 要求比 A 的输出间隔更紧。

| C 本轮行数 | 合批投影 M | LM Head 行数 | 轮耗时 ms | B 的 TTFT ms | 两项同时满足 |
|---:|---:|---:|---:|---:|---|
| 256 | 289 | 3 | 7.98870 | 19.78774 | 否 |
| 190 | 223 | 2 | 7.70384 | 19.50287 | 否 |
| **189** | **222** | **2** | **7.69952** | **19.49855** | **是** |

这样把 B 的首 Token 提前了约 0.289 ms，C 则从 8.788 ms 延后到 15.580 ms。输出吞吐从 243.67 变为 243.41 tok/s。B 的理论余量仅约 1.45 µs，线上部署必须另留开销。可把目标临时放宽到 19.505 ms 复算 190 行的边界。

## 如何计算两个期限

令 aᵢ 为到达时间，uᵢ 为上次输出时刻，t 为当前轮首。F 和 S 分别是首 Token 与相邻输出间隔的目标。两类请求对应的剩余时间为

$$
R_i^{first}=a_i+F-t,\qquad R_i^{next}=u_i+S-t
$$

对于入选的正常 Decode 请求集合 D，先要求整轮时间不超过最小的下一次输出预算。没有正常 Decode 时不加此限制。首次输出之前不检查 Token 间隔。在缓存抢占和重算期间，下一个输出的实际间隔仍从上次发出 Token 算起。

### 给多轮 Prefill 留时间

首 Token 不一定在本轮产生。设最早到期且已入选的提示词长度为 P，已处理 h 行，本轮候选处理 q 行。还要处理 L = P − h − q 行。按单请求上限与每轮上限的较小值把 L 切为未来各块。按递增的历史长度调用相同的 Planner，独立计算各块，最后一块带 LM Head。剩余时间估计为

$$
E_i(q)=\sum_{k=1}^{n}T_{solo}(h_k,q_k),\qquad E_i(q)=0\ \mathrm{if}\ L=0
$$

在同一次模拟中缓存相同提示词长度和历史位置的剩余耗时。未来独占设备、没有新增抢占和其他请求争用是估算假设。若单独试算因容量失败，记录 `forecast_unavailable` 并沿用已有调度选择。最终判定始终使用实际重放产生的输出时刻。

### 如何选块

对本轮最早到期的提示 i，在正常 Decode 约束之外增加一项。

$$
T_{round}\le\min\left(\min_{j\in D}R_j^{next},\ R_i^{first}-E_i(q_i)\right)
$$

1. **先选请求。** 原有 DP 副本独立调度。正常 Decode 在前，已输出过且需要重算的请求其次，未输出的请求在后。未输出组按绝对首 Token 截止时间排序。同期限按配置的优先级、剩余提示长度和原始顺序打破平局。禁止抢占时先保留驻留请求。
2. **先满足容量与 Decode。** 试算实际的共享投影、独立序列状态、量化、通信和 LM Head，检查设备容量、KV 页与 Token 上限。启用 TPOT 目标时沿用[上一版的整数二分](dynamic.md)。
3. **再保护最早到期的提示。** 对当前候选队列，保持该提示能取得的最大进度，预留后续块时间。若它的剩余时间更紧，就二分削减排在它后面的行数。若连每条一行也不满足，逐个暂缓队尾 Prefill 并重新评估。暂停保留缓存。选择第一个达标的队列前缀，再尽量增加其余行数。
4. **发生冲突时优先保障 Decode。** 没有可达标的首 Token 候选时，选择试过的方案中该提示预计完成最早的一项，标记 `at_risk`。若 Decode 已占满槽位，提示继续等待。仅 Decode 也超时则继续执行并记录实际超限。没有请求因为目标过紧被悄悄删除。

二分只在固定请求顺序、保持主要提示进度时使用，假设追加较低优先级的行不会降低本轮成本。调度器每轮只对最早到期的入选提示做剩余时间预测，未对全部请求组合和未来到达做全局优化。所有请求的实际 TTFT 和输出间隔都会复核。某次搜索没有返回结果，只说明当前策略和候选集没有找到达标方案。

## 调用与搜索

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --batch 3 --requests examples/models/qwen3.8-27b/deadlines.json --block 16 --max-num-batched-tokens 768 --prefill-chunk-size 512 --target-ttft-ms 19.5 --target-tpot-ms 8
```

```bash
ifsim search examples/models/qwen3.8-27b --device b200 --cards 1 --batches 1 2 3 4 --chunk-sizes 128 256 512 --requests examples/models/qwen3.8-27b/deadlines.json --block 16 --max-num-batched-tokens 768 --target-ttft-ms 19.5 --target-tpot-ms 8 --limit 12
```

```python
import json
from pathlib import Path
from ifsim import DEVICES, Model, Plan, analyze, predict, search

root = Path("examples/models/qwen3.8-27b")
model = Model.from_hf(root)
options = dict(requests=json.loads((root / "deadlines.json").read_text()),
               device=DEVICES["b200"], block=16, max_num_batched_tokens=768,
               target_ttft_ms=19.5, target_tpot_ms=8)
r = predict(model, Plan(batch=3), prefill_chunk_size=512, **options)
print(r.ttft_slo, r.tpot_slo, r.joint_slo)
print(r.timeline[1]["ttft_decision"])
report = analyze(model, Plan(batch=3), prefill_chunk_size=512, **options)
plans = search(model, 1, batches=[1, 2, 3, 4], chunk_sizes=[128, 256, 512], **options)
```

两项目标都要求提供 `requests`，单位为 ms，值必须是有限正数。只设 TTFT 时保留 Decode 排序但不限制其输出间隔。只设 TPOT 或都不设时保持原有调度方式。搜索时，`target_ttft_ms` 排除任一请求首 Token 超限的方案，`target_tpot_ms` 排除任一相邻输出间隔超限的方案。`max_ttft_ms` 和 `max_tpot_ms` 仍只对请求平均值做事后过滤。

## 读懂报告

| 报告字段 | 含义 |
|---|---|
| `ttft_slo` | 按请求统计首 Token 超限数和达标率。 |
| `tpot_slo` | 按输出间隔统计，单 Token 请求没有间隔。 |
| `joint_slo` | 两项目标同时启用时，按请求统计首 Token 及全部间隔均达标的比例，失败 ID 去重。 |
| `requests[].ttft_slack_ms` | 首 Token 目标减实际 TTFT，负数表示超限。 |
| `timeline[].ttft_decision` | 各待首 Token 请求的剩余预算、受保护请求、预留时间、预计余量和是否调块。 |
| `blocked_by` | 未入选时显示槽位、容量或 Decode 时间预算限制。 |
| `missed_ttft_ms` | 首 Token 输出轮记录超限请求及实际 TTFT。 |
| `ttft_miss_phase` | 截止时刻在首次执行前（queue）、此前多轮执行或暂停中（prior_rounds）、最终块内（final_chunk）。用于定位超限时段。 |

## 目标敏感性

运行 `python examples/models/qwen3.8-27b/dual_slo.py` 可生成同目录的 `b200-dual.csv`。表中每行共 3 个首 Token 和 7 个输出间隔。

| TTFT / 间隔目标 ms | C 分块 | 首 Token 超限 | 间隔超限 | 双达标请求 | tok/s |
|---|---|---:|---:|---:|---:|
| 20 / 8 | 256 | 0 | 0 | 3/3 | 243.67 |
| 19.5 / 8 | 189 + 67 | 0 | 0 | 3/3 | 243.41 |
| 19 / 8 | 73 + 183 | 0 | 0 | 3/3 | 243.42 |
| 18 / 8 | 256（推迟到下一轮） | 1 | 0 | 2/3 | 243.67 |
| 19.5 / 7 | 26 + 48 + 58 + 58 + 66 | 1 | 0 | 2/3 | 163.47 |
| 19.5 / 6 | 256（等待 Decode） | 2 | 7 | 0/3 | 134.56 |

时间由理论模型给出，不含候选试算、调度、内核启动和采样耗时。[多 EP 动态轨迹](ep-continuous.md)按同步完成时间核对所有请求的真实间隔。实际服务应预留余量，并用实测流量校准。
