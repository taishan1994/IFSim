# CUDA Graph、Stream 与 DMA 队列

**CUDA Graph 改变主机提交次数，Stream 决定命令何时可以执行，DMA 引擎决定有多少笔复制能同时开始。** 命令开始后，IFSim 再按当前内核的 HBM 和链路需求分配带宽。三者分别影响提交、排队和执行时间。

不提供 `cuda` 时保留原有估算。仅设置 `cuda_graph=True` 可以统计捕获和回放次数。提交、捕获和回放时间默认均为零，硬件峰值算力和带宽无法单独确定这些延迟。以下示例均为纯理论情景。

## 1. 在单卡 B200 上比较 Graph 开关

Qwen3.8-27B，BF16，单请求，输入 8192，输出 1024。最后一轮 Prefill 产生首个 token，之后执行 1023 轮 Decode。假设每次普通内核提交暴露 0.5 微秒，每个新图捕获与实例化合计 1000 微秒，每次图回放暴露 5 微秒。这些是便于复算的输入，未用实测拟合。

```python
from ifsim import CudaConfig, DEVICES, Model, Plan, predict, search

model = Model.from_hf("examples/models/qwen3.8-27b")
options = dict(device=DEVICES["b200"], prompt=8192, output=1024, exact_decode=True)
for mode in ("off", "decode", "all"):
    cuda = CudaConfig(cuda_graph=mode != "off",
                      graph_scope="decode" if mode == "decode" else "all",
                      launch_us=.5, capture_us=1000, replay_us=5)
    result = predict(model, Plan(), cuda=cuda, **options)
    print(mode, result.execution["cuda_totals"], result.ttft_ms, result.tpot_ms)
```

| 策略 | 捕获 | 图回放 | 暴露开销合计 ms | TTFT ms | 平均 TPOT ms | 输出 token/s |
|---|---:|---:|---:|---:|---:|---:|
| 关闭 | 0 | 0 | 460.2800 | 205.2469 | 7.2238 | 134.823 |
| 仅 Decode | 1 | 1023 | 6.5565 | 205.2469 | 6.7802 | 143.389 |
| 全程 | 2 | 1024 | 7.1200 | 205.8104 | 6.7802 | 143.377 |

单次 Prefill 计 883 个逻辑内核，普通提交共 441.5 微秒。冷图第一次执行需要 1005 微秒，因此全程开启会使 TTFT 多 0.5635 ms。单轮 Decode 计 899 个逻辑内核，普通提交共 449.5 微秒。仅 Decode 开启时，第一次 Decode 支付捕获成本，后续同形状轮次只支付回放成本。首个生成间隔仍可能高于平均 TPOT。

### 计算盈亏平衡点

令 K 为相同执行图的逻辑内核数，n 为复用次数，L 为每个普通提交的暴露时间，C 为首次捕获和实例化时间，R 为每次回放时间。三者统一使用微秒。

$$
T_{eager}=nKL,\qquad T_{graph}=C+nR
$$

当 KL 大于 R 时，图回放严格节省时间的最小执行次数为

$$
n_{min}=\left\lfloor\frac{C}{KL-R}\right\rfloor+1
$$

按本例的 Decode 参数，1000 ÷ (899 × 0.5 − 5) ≈ 2.25，第三轮开始累计收益为正。若 KL 不大于 R，则增加复用次数也无法获得正收益。若假定图已预热，可设置 `capture_us=0`。同一批次的 GPU 计算量和 KV 字节不因 Graph 开关直接变化。

### 什么情况下重新捕获

- `graph_scope="decode"` 只捕获纯 Decode 轮次，Prefill、混合批次和重算继续普通提交。`all` 允许所有轮次参与。
- 每个 DP 副本维护独立的图缓存。连续批次按各 EP 队列的查询长度、Decode/发射标志、算子序列和投影形状匹配。假设历史长度与页表可以通过固定地址的元数据更新。批次结构或算子形状改变可能触发新捕获。
- 试探分块、迁移和时限候选只读缓存。实际执行后才记录新图。不同 predict 调用和搜索候选各自冷启动。
- 静态分析使用 `execution.cuda_totals` 与 `execution.submissions`。若用中点抽样，单个样本的 capture_ms 已按 weight 摊销。图形状随上下文变化时使用 `exact_decode=True`。连续批次逐轮计价，查看 `metrics.cuda` 和 `timeline[].cuda`。
- 输入的 launch_us 和 replay_us 表示未被其他工作隐藏的主机时间。如果已经扣除了重叠，不要再次扣减。Graph 只覆盖模型执行路径，调度器发起的动态迁移单独排队。

## 2. 从提交到复制完成

沿用[并发迁移案例](concurrent-migration.md)。4 张 B200，TP=2、DP=2，每个副本 4 个并发槽。两笔请求各有 179.75 MiB 状态需要迁移。为了单独观察设备资源，本节将全部主机提交开销置零。

```python
import json
from pathlib import Path
from ifsim import ServingConfig

trace = json.loads(Path("examples/models/qwen3.8-27b/concurrent-arrivals.json").read_text())
serving = ServingConfig("fixed", 16, dp_migration="balance", max_inflight=2,
                        copy_overlap=1, contention="full")
cuda = CudaConfig(copy_streams=2, dma_engines=1, arbitration="kernel",
                  priority="fair", kernel_trace=True)
r = predict(model, Plan(tp=2, dp=2, batch=4), device=DEVICES["b200"],
            requests=trace, block=16, serving=serving, cuda=cuda)
for event in r.metrics["dp"]["events"]:
    print(event["request"], event["copy_stream"], event["source_engine"],
          event["start_ms"], event["dma_start_ms"], event["end_ms"])
row = next(x for x in r.timeline if x.get("copy_requests"))
print(row["stream_trace"][:10])
```

| 配置 | 控制对象 |
|---|---|
| ServingConfig.max_inflight | 调度器可同时接纳的迁移请求数，包含等待中的复制 |
| CudaConfig.copy_streams | 每个源 DP、EP 组的复制流数，按提交顺序轮转分配 |
| CudaConfig.dma_engines | 每个端点组可同时执行的逻辑复制数，源和目标必须同时可用 |
| ServingConfig.copy_overlap | 允许模型计算与复制重叠的工作比例 |
| ServingConfig.contention | none 只模拟复制之间竞争，hbm 加入计算访存，full 还加入计算通信 |

省略流数和引擎数时，不额外限制已有的 max_inflight。显式值必须是正整数。逻辑引擎数是情景参数，不能从 B200 型号直接推断。

1. **接纳**。在轮次边界检查容量、预计收益和时限。等待期间保留源页和目标页，迁移请求暂停生成。预测阶段以现有队列剩余独占时间估计最早启动时刻。
2. **Stream 依赖**。同一复制流按 FIFO 执行。只有队首命令可以申请引擎，其余命令的等待计入 stream_wait_ms。
3. **DMA 排队**。按接纳顺序扫描可执行队首。只有两端都有可用引擎时才同时分配，避免先持有一端、再等待另一端。等待引擎的时间计入 engine_wait_ms。无关端点可以独立推进。
4. **执行和释放**。引擎在启动、源读、传输、目的写的整个过程中保留。最后一个 PP 分片写完后释放引擎和源页，目标端才能恢复请求。已启动的目标批次不会插入新请求。

单笔迁移的实际延迟满足

$$
T_{move}=W_{stream}+W_{engine}+T_{isolated}+W_{HBM}+W_{link}
$$

在示例的公平仲裁下，1 条流和 2 个引擎时，第二笔在流内等待 0.141497 ms。改为 2 条流和 1 个引擎，等待时间相同，原因变成引擎不足。两种情况都只有 1 笔实际运行。两条流和两个引擎允许两笔同时复制，仍要竞争共同的 HBM 和链路。

## 3. 逐内核仲裁

`arbitration="round"` 使用轮平均流量。`kernel` 按模型真实层序展开 Planner 中的重复层模板，把序列局部的 Attention 和 GDN 工作放回对应输出投影之前。串行 PP 在阶段交界处插入传输。模型计算与集合通信沿数据依赖串行推进，独立复制流可以同时执行。

假设内核 k 独占时间为 t 毫秒，对资源 r 的访问量为 M 字节，峰值带宽为 B 字节每秒。只有当前内核实际访问的资源参与竞争。

$$
a_{kr}=\min\left(1,\frac{1000M_{kr}}{B_r t_k}\right),\qquad \sum_i a_{ir}x_i\le1
$$

x 表示任务相对于独占速度的进度比例。内核完成、复制阶段切换、新请求到达或解除阻塞后，重新计算进度。内核等待按各时间段累积。

$$
W_k=\sum_j(1-x_{kj})\Delta t_j,\qquad T_k=t_k+W_k
$$

- `fair` 对所有竞争者按相对进度做最大最小公平分配。
- `compute_first` 先分配模型计算及通信，再把余量给复制。若连续出现带宽饱和内核，复制可能长时间无法推进。
- `copy_first` 先服务 DMA，再把余量给模型路径。加快单笔复制可能延长整批完成时间。

例如 2 条流、2 个引擎和 fair 模式下，A、C 开始源读时，E、G 同时 Decode。下面节选源端第一层的实际理论轨迹，单位微秒。

| 内核 | 独占 | 额外等待 | 原因 |
|---|---:|---:|---|
| embedding | 0.00532 | 0.01064 | 与两笔源读竞争 HBM |
| embedding_reduce | 0.02276 | 0 | 此刻复制处于源读阶段，未占用链路 |
| gdn_qkv | 6.81425 | 13.62851 | 三方共享 HBM |
| gdn_z | 4.08962 | 8.17923 | 源读仍未结束 |

这也说明为何整轮平均和逐内核估算会不同。通信内核出现的具体时刻，决定它是否与复制的链路传输相遇。

| 仲裁方式 | 复制流 / 引擎 | DMA 占用区间并集 ms | 计算额外等待 ms | 整批耗时 ms |
|---|---|---:|---:|---:|
| 轮平均，公平 | 2 / 2 | 0.270700 | 0.129270 | 93.087473 |
| 逐内核，公平 | 1 / 2 | 0.295302 | 0.036922 | 92.982840 |
| 逐内核，公平 | 2 / 1 | 0.295302 | 0.036922 | 92.982840 |
| 逐内核，公平 | 2 / 2 | 0.270813 | 0.024865 | 92.983067 |
| 逐内核，计算优先 | 2 / 2 | 28.353310 | 0 | 107.787420 |
| 逐内核，复制优先 | 2 / 2 | 0.258380 | 0.233897 | 93.192099 |

## 4. 搜索与核对

```python
rows = search(model, 4, batches=[4], dp_sizes=[2], requests=trace,
              device=DEVICES["b200"], block=16, serving=serving,
              copy_stream_counts=[1, 2], dma_engine_counts=[1, 2],
              arbitrations=["kernel"], priorities=["fair", "compute_first", "copy_first"])
for x in rows:
    print(x.plan, x.execution["cuda"], x.output_tps)
```

```shell
python -m ifsim search examples/models/qwen3.8-27b --device b200 --cards 1 --batches 1 --prompt 8192 --output 1024 --exact-decode --cuda-graph-modes off on --graph-scope decode --launch-us 0.5 --capture-us 1000 --replay-us 5
python -m ifsim predict examples/models/qwen3.8-27b --device b200 --tp 2 --dp 2 --batch 4 --block 16 --requests examples/models/qwen3.8-27b/concurrent-arrivals.json --estimator fixed --initial-output 16 --dp-migration balance --max-inflight 2 --copy-overlap 1 --contention full --arbitration kernel --copy-streams 2 --dma-engines 2 --priority fair
```

用 `--cuda-graph` 开启，`--no-cuda-graph` 关闭。Python 搜索传入 `cuda_graph_modes=[False, True]`。predict、analyze、search 和 sensitivity 共享配置。运行 `python examples/models/qwen3.8-27b/cuda_streams.py` 可复算同目录的 `b200-cuda-graph.csv` 与 `b200-cuda-streams.csv`。

| 字段 | 含义 |
|---|---|
| metrics.dp.peak_inflight / peak_dma | 已接纳峰值与实际运行的 DMA 峰值 |
| metrics.dp.copy_wall_ms / dma_wall_ms | 包含排队的在途区间并集与实际引擎占用区间并集 |
| metrics.dp.events | 每次提交、引擎启动与完成时刻、流编号、两端引擎编号及分项等待 |
| timeline[].cuda.stall_by_op_ms | 按算子汇总的争用延迟，仅有等待时出现 |
| timeline[].stream_trace | 开启 kernel_trace 后记录的阶段、层号、流、独占时间、等待及起止时刻 |
| execution.submissions[].program | 静态模式开启 kernel_trace 后的逻辑执行序列 |

### 适用范围

逻辑内核来自 IFSim 的算子拆解。实际框架可能融合或拆分内核。当前模型沿单条模型关键路径推进，EP 使用 Planner 选定的关键源端，未动态重选每个非关键源端的路径。流优先级是资源分配假设，不等同于 CUDA 驱动的抢占保证。逻辑 DMA 引擎按端点组整笔占用，[CTA 驻留、SM 抢占与图私有显存池](sm-residency.md)可独立开启。图缓存假设不淘汰，未模拟驱动命令缓冲、多条独立计算分支同时占用 SM、地址重绑定与动态填充。精确回放长轨迹时，建议只对需要检查的短案例开启逐内核明细。
