# 并发迁移、带宽共享与计算争用

两笔迁移能否同时加速，取决于它们经过哪些端口、占用哪张卡的 HBM，以及同期计算需要多少带宽。**两笔等长请求共用同一带宽瓶颈时，允许同时复制，也可能与逐笔复制耗时相同。** 如果同时运行 Decode，复制和计算还会相互拖慢。

本页沿用[跨 DP 调度与异步复制](dp-migration.md)的请求归属、KV 和 GDN 状态大小、显存和时限检查。新增的资源分配只作用于跨 DP 传输。所有数字均由模型结构、硬件规格和明确的资源共享假设计算，无需 GPU 或实测数据。

## 1. 复现四张 B200 的对照

Qwen3.8-27B，BF16，TP=2、DP=2，每个副本最多 4 个请求。8 个请求同时到达，输入均为 512，输出依次为 8、1、16、1、12、1、20、1。调度使用 16 个输出的固定先验。首轮结束后，DP 1 的 B、D、F、H 均完成，DP 0 仍有 A、C、E、G。按负载均衡策略将 A 和 C 迁往 DP 1。

在仓库根目录运行 `python examples/models/qwen3.8-27b/concurrent_migration.py` 生成 `b200-concurrent-migration.csv`，包含机内及跨机共 16 组结果。

```python
import json
from pathlib import Path
from ifsim import DEVICES, Model, Plan, ServingConfig, predict, search, sensitivity

root = Path("examples/models/qwen3.8-27b")
m = Model.from_hf(root)
plan = Plan(tp=2, dp=2, batch=4)
cfg = ServingConfig(estimator="fixed", initial_output=16, dp_migration="balance",
                    max_inflight=2, copy_overlap=1, contention="full")
opts = dict(device=DEVICES["b200"], block=16, serving=cfg,
            requests=json.loads((root/"concurrent-arrivals.json").read_text(encoding="utf-8")))
r = predict(m, plan, **opts)
dp = r.metrics["dp"]
for event in dp["events"]:
    print(event["request"], event["bytes"], event["ms"], event["link_gbs"])
    for segment in event["slices"]:
        print(segment["phase"], segment["start_ms"], segment["end_ms"], segment["fraction"])
print(dp["copy_wall_ms"], dp["compute_stall_ms"], r.elapsed_ms, r.output_tps)
```

| 情景 | 在途上限 | 复制占用 ms | 计算额外等待 ms | 整批 ms | 输出 token/s |
|---|---:|---:|---:|---:|---:|
| 机内同步 | 1 | 0.258380 | 0 | 93.216583 | 643.662 |
| 机内同步 | 2 | 0.258380 | 0 | 93.216583 | 643.662 |
| 机内异步，计算独立 | 2 | 0.258380 | 0 | 92.958202 | 645.451 |
| 机内异步，共享 HBM | 2 | 0.270609 | 0.024467 | 92.982670 | 645.282 |
| 机内异步，共享 HBM 和链路 | 2 | 0.270700 | 0.129270 | 93.087473 | 644.555 |
| 跨机异步，共享 HBM 和链路 | 2 | 3.830815 | 0.024467 | 92.982670 | 645.282 |

跨机采用 `Topology(2, 100, 50)`，每节点 2 卡，节点单向总带宽 100 GB/s，每卡上限 50 GB/s。机内和跨机的最后完成时间都由长请求 G 决定。跨机迁移使用网络端口，和源端机内 TP 通信分开计费。在这个假设下，跨机情景平均 TPOT 仍从机内的 3.393435 ms 上升到 3.576156 ms。比较部署时还要检查被迁移请求的输出间隔。

## 2. 调度器如何接纳多笔迁移

| 参数 | 默认 | 作用 |
|---|---|---|
| dp_migration | off | balance 优先降低负载差，cost_aware 检查预测净收益 |
| max_inflight | 1 | 所有 DP 副本同时在途的迁移请求数上限，包含启动、读、传输和写回 |
| copy_overlap | 0 | 允许独立计算重叠的复制工作比例，范围 0 到 1 |
| contention | none | none 仅考虑复制之间的竞争，hbm 额外考虑计算访存，full 再考虑计算通信 |
| startup_us | 0 | 每次迁移的固定启动时间，单位微秒 |

1. 在两个副本均到达计算边界时，选择一个符合进度、页预算和时限要求的请求。选中后，立即从源端可执行队列移出，并将其预测负载、槽位和页预留计入目的端下一次试算。
2. 重算负载并继续选取，直到达到上限或没有合格候选。同一副本可以并发发送多笔，也可以并发接收多笔。当前调度不允许同一副本同时充当跨 DP 发送端和接收端。
3. 源页保留到传输结束，目的页在开始时预留。每张卡对所有在途请求的页数求和，GDN 逐请求保留状态。端点启动计算时同时检查这些页、状态和计算工作区。容量不足时可以等复制结束后重试。
4. 每次完成写回都独立切换所有权。短请求可以先恢复，不需要等待其他迁移。被迁移请求不会在复制期间产生新 token。

成本感知策略预估每个阶段与当前在途任务可能共用的资源，按剩余阶段的最大需求叠加，再加入允许重叠部分的两端计算需求。计算净收益时也估计源端计算延迟。这个判断只使用当时可见的批次信息。后续加入的流、提前完成和热点变化在事件回放中重新计算，最终由回放实际时刻判断 TTFT 和逐 token 时限。

## 3. 拆分单笔迁移

对每个 PP 阶段 k，令 V 为一个 TP 分片的有效 KV 与常驻递归状态字节，E 为目的端重建页表写入的字节。TP 分片并行，PP 阶段串行。每笔迁移只启动一次。以下带宽均以 B/s 计，时长单位 ms。

$$
T_0=\frac{startup_{us}}{1000}+1000\sum_k\left(\frac{V_k}{B_{HBM}}+\frac{V_k}{B_{link}}+\frac{V_k+E_k}{B_{HBM}}\right)
$$

| 阶段 | 占用的资源 | 报告中计入传输字节 |
|---|---|---|
| startup | 固定延迟 | 0 |
| read | 源端 HBM | 0 |
| link | 源端发送口、目的端接收口，跨机再占两端节点网络带宽 | TP × V |
| write | 目的端 HBM，含页表重建 | 0 |

源读、目标写各影响时间，网络字节只在 link 计一次。对本例，16 层 GQA 占 33,554,432 B，48 层 GDN 占 154,927,104 B。每笔合计 188,481,536 B，两个 TP 分片各 94,240,768 B。每卡 HBM 为 7,700 GB/s，单向机内链路为 900 GB/s。无争用时读写各 0.012239 ms，传输 0.104712 ms，总计 **0.129190 ms**。

## 4. 端口和节点如何分带宽

每个资源的可用容量归一化为 1。以 i 表示当前可执行的复制阶段或计算轮次，需求 a 表示任务独占速度运行时占用资源 r 的比例。进度比例 x=1 表示按独占速度运行。

$$
0\le x_i\le1,\qquad \sum_i a_{ir}x_i\le1
$$

机内链路按源卡发送、目的卡接收分别计费。跨机除了每个 TP 组的网络端口，还要检查节点共享带宽。设每节点 g 张卡，单分片网络速度 b 由 Planner 的 network_rate 给出，节点单向容量为 N。同一节点上并行 TP 分片的节点需求为

$$
a_{node}=\frac{b\min(TP,g)}{N}
$$

例如两张不同卡各有 50 GB/s 端口，共用节点出口 50 GB/s。两笔相同的跨机复制各获 25 GB/s。将节点出口改为 100 GB/s 后，两笔都能按 50 GB/s 执行。没有公共资源的复制互不降速。

采用**归一化进度的最大最小公平分配**。所有任务从零速开始，对尚未饱和的任务集合 U 同步加速，直到某个资源用尽或任务到达独占速度。令 R 表示剩余容量。

$$
\Delta x=\min\left(\min_{i\in U}(1-x_i),\min_{r:\sum_{i\in U}a_{ir}>0}\frac{R_r}{\sum_{i\in U}a_{ir}}\right)
$$

固定占满资源上的任务，再把其他资源的余量分给仍能加速的任务。分配对象是相对独占速度，因此两笔独占速度不同的传输可以获得不同的 GB/s。

## 5. 计算如何影响复制

每个 EP 源端取 Planner 的本轮 HBM 字节、机内通信字节、跨机通信字节。将各项流量平均分到 PP 阶段，用本轮独占耗时估计资源需求。若总字节为 M、独占轮耗时为 T 毫秒、带宽为 B，则

$$
a_{compute}=\min\left(1,\frac{1000M}{PP\cdot B\cdot T}\right)
$$

仅在 DMA 正使用的资源上加入计算需求。原有算子模型已经核算的计算通信保持原定价。计算通信采用对称收发近似。full 模式下，本例第一轮在 28.932363 ms 结束，A、C 同时开始复制，E、G 在源端继续 Decode。

| 阶段 | 每笔进度比例 | 实际时长 ms | 原因 |
|---|---:|---:|---|
| 源读 | 0.333430 | 0.036707 | 两笔复制和一轮接近带宽饱和的 Decode 共用 HBM |
| 传输 | 0.499783 | 0.209515 | 两笔复制和少量 TP 通信共用发送口 |
| 目的写 | 0.500000 | 0.024478 | 两笔复制共用目的 HBM |

两笔均在 29.203063 ms 完成。每笔耗时 0.270700 ms，累计约 0.541399 ms。两笔同时开始并结束，实际占用时间为 0.270700 ms。源端 Decode 在上述三个阶段也受到不同程度的影响，额外等待 0.129270 ms。该等待已计入轮次、生成时刻与最终吞吐。

## 6. 时间推进与守恒检查

设任务剩余独占工作量为 W 毫秒，下个请求到达还需 A 毫秒。复制允许重叠的比例为 u，当已完成独占工作量达到 (1−u)T₀ 后，该笔复制解除对独立计算的阻塞。同一端点须等所有相关复制都解除阻塞。令 B 表示尚未解除阻塞的剩余工作量。

$$
\Delta t=\min\left(A,\min_i\frac{W_i}{x_i},\min_{j:B_j>0}\frac{B_j}{x_j}\right),\qquad W_i'=W_i-x_i\Delta t
$$

每次到达、阶段切换、计算完成或解除阻塞都会触发重新分配。一笔传输结束后，另一笔可立即取得释放的带宽。计算停顿按每段 (1−x)Δt 累加。独占工作量与实际时间分开推进，避免对同一段时间重复扣费。

| 结果字段 | 核对方式 |
|---|---|
| metrics.dp.peak_inflight | 实际并发峰值不超过配置上限 |
| metrics.dp.copy_ms | 各次迁移耗时之和，等于独占耗时总和加 link_wait_ms 和 hbm_wait_ms |
| metrics.dp.copy_wall_ms | 所有在途区间的并集长度，包含启动、读写，排除中间空闲 |
| metrics.dp.compute_stall_ms | 所有受影响副本的计算延迟之和，不可再加到端到端耗时 |
| events[].slices | 查看阶段、时刻、资源、进度比例与聚合带宽。各段 bytes 求和等于本笔传输字节 |
| events[].link_gbs | 所有 TP 分片总字节除以实际链路阶段时长，以十进制 GB/s 表示 |
| timeline[].contention_slices | 受影响的计算区间及资源需求，等待同时列入 ops_ms.copy_contention |
| timeline[].pinned_by_rank | 每个 EP 源端额外保留的页数与请求状态份数 |

hidden_ms 统计与计算轮次同时存在的时间，轮次可能已降速。它不能直接换算成总耗时收益。

## 7. 搜索与适用范围

```python
rows = search(m, 4, batches=[4], dp_sizes=[2], **opts,
              inflight_limits=[1, 2], contention_modes=["none", "hbm", "full"])
for x in rows:
    print(x.plan, x.execution["serving"], x.metrics["dp"]["copy_wall_ms"], x.output_tps)
print(sensitivity(m, plan, "max_inflight", [1, 2, 4], **opts))
```

```shell
python -m ifsim search examples/models/qwen3.8-27b --device b200 --cards 4 --dp-sizes 2 --batches 4 --block 16 --requests examples/models/qwen3.8-27b/concurrent-arrivals.json --estimator fixed --initial-output 16 --dp-migration balance --copy-overlap 1 --inflight-limits 1 2 --contention-modes none hbm full --limit 20
```

生产规划可固定 contention 为 full，再搜索允许同时在途的请求数。三种争用模式用于比较建模假设。将 none 模式排在前面只说明忽略部分争用后估算更乐观。

模型假设同构 DP 副本、对齐的 TP 分片和双向独立端口。本页使用轮平均流量近似计算需求。需要逐内核争用、复制排队和提交时间时，请参阅 [CUDA Graph、Stream 与 DMA 队列](cuda-streams.md)。未模拟交换机内部路径、协议包头、跨作业流量。另可启用[SM 抢占情景](sm-residency.md)。最大最小公平是一个理论分配假设，不能直接代表硬件仲裁结果。
