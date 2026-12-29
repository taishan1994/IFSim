# 异构 PD 分离与吞吐搜索

从单请求分块扩展到 P 端多请求、DP 和 EP 时，参阅[逐层传输、内核 HBM 争用及固定预算下的有效吞吐](pd-resources.md)。

在 4 张卡、16 个请求的 Qwen3.8-27B 算例中，要求每个请求 TTFT ≤ 2 s，每次输出间隔 ≤ 30 ms。**本次枚举中满足约束且输出吞吐最高的方案是 1 张 B200 做 Prefill、3 张 H200 做 Decode，每个 D 实例最多驻留 4 个请求，闭环并发 8。** 输入吞吐 27,950.65 token/s，输出吞吐 436.73 token/s。

2P + 2D 可以达到 521.51 token/s，但有一次输出间隔达到 30.72 ms。只看平均 TPOT 会选中这个违约方案。下文用相同理论模型解释每个请求如何从 P 移交给 D，以及这两个约束怎样改变搜索结果。

## 1. 一个请求何时可以开始 Decode

![四块 Prefill、KV 发送和首轮 Decode 的理论时间线](pd-timeline.svg)

请求 0 在 0 ms 到达。输入 8192，输出 128，每 2048 个 token 为一块。P 端的最后一个分块执行 LM Head 并发出第一个 token。D 端需要全部有效缓存和最终递归状态，后续执行 127 轮 Decode。若只生成一个 token，则直接在 P 结束，不发 KV、也不占 D 槽位。

分块 | P 计算区间 (ms) | 有效负载 (B) | 数据传输区间 (ms)
---|---:|---:|---:
1 | 0 – 50.039 | 134,217,728 | 50.041 – 53.397
2 | 50.039 – 100.832 | 134,217,728 | 100.834 – 104.189
3 | 100.832 – 152.357 | 134,217,728 | 152.359 – 155.715
4 | 152.357 – 204.946 | 289,144,832 | 204.948 – 212.177

前三块传输与请求 0 后续的 Prefill 重叠，共隐藏约 10.066 ms 的数据传输。第四块传输时，P 已经可以计算请求 1。D 在 212.177 ms 开始计算，223.037 ms 输出第二个 token。

- 首 token 时间为 204.946 ms。这里请求 0 没有排队。
- 最后一块含 134,217,728 B 的 KV 和 154,927,104 B 的 GDN 状态。总链路上限 50 GB/s，发送和接收各限 40 GB/s，单流实际取 40 GB/s。每个对端启动时间假设为 2 μs。
- 交接等待为 0.002 + 289,144,832 / 40,000,000 = 7.2306 ms。第一轮 Decode 耗时 10.8601 ms，两者合计 18.0907 ms。这是请求 0 的第一个输出间隔。

## 2. 计算和传输如何联合计价

### 2.1 两套设备，一套算子计算

P、D 各自调用 [Continuous Batching](continuous.md) 的单轮估价函数，分别使用本池 GPU 的算力、HBM 带宽、显存、并行布局和池内拓扑。每个分块的历史长度、查询行数和是否输出 logits 独立计价。D 端逐 token 推进，允许同一批请求拥有不同历史长度。批内合并线性投影等可共享操作，注意力按各自历史计算。

记第 i 个请求到达时间为 a，开始计算的时间为 s，分块 c 的理论耗时为 p，最后一块为 m。首 token 的时刻和延迟满足

$$
F_i=s_i+\sum_{c=1}^{m_i}p_{ic},\qquad TTFT_i=F_i-a_i
$$

启用 `trace=true` 后，`timeline` 中的 `prefill` 和 `decode` 事件给出 `ops_ms`、批内 ID、计算时间区间和预留页数。加 `kernel_details=True` 可读取内核细节。CUDA Graph 的捕获记录和私有池按实例分别维护。

### 2.2 分块只传新产生的有效行

假设提示长度为 L，滑窗长度 W，第 c 块的半开区间为 [a,b)。只传位于最终驻留窗口的新增行。无滑窗时视作 W=L。

$$
I_c=[a_c,b_c)\cap[\max(0,L-W),L)
$$

沿用[异构重分片](kv-reshard.md)的源、目标位置余数交集。令每张源卡 u 发往目标卡 v 的增量为 D，分块总量为

$$
V_c=\sum_{u,v}D_{cuv}
$$

- 按实际 KV 头、PP 层、TP 副本和 CP/DCP 分片映射到目标卡。量化 scale、MLA 压缩向量和 DSA 索引都计入。
- GDN 只在最后一块发送一次 FP32 递归状态和卷积历史。不会把 4 份中间状态全部传给 D。
- `pipeline=false` 时等待最后一块完成，再发送一次全部有效缓存。两种模式使用相同的 P 分块计算，便于单独比较传输重叠的影响。跨请求仍可异步传输。

### 2.3 多请求带宽竞争

每个请求分块形成一条逻辑流。最忙端点的对端数为 d，单对端启动时间为 α。该流在块计算完成 dα 时间后进入带宽分配。启动等待期间不消耗链路带宽。网络速率使用十进制 GB/s，换算成 B/ms 需乘以 10⁶。

令 x 为各活动流的传输速率，资源 r 包括共享网络、每个 P 实例的发送端、每个 D 实例的接收端，以及各 GPU 的 HBM。流 f 每传 1 B 对资源 r 的需求系数为 w。

$$
\sum_f w_{rf}x_f\le B_r
$$

网络和经过的实例端口系数为 1。某 GPU 的系数为该卡发送或接收字节占该流总量的比例。使用最大最小公平分配，所有未受限的流从相同速率开始增加，某项资源饱和时固定使用它的流，再将剩余带宽分给其他流。例如总带宽为 50 GB/s，三条流中第一条最多 10 GB/s，分配结果为 10、20、20 GB/s。

设 R 是剩余字节，下一次外部事件可能是新请求、分块结束、启动结束或 Decode 完成。时间轴每次推进到最近的事件。

$$
\Delta t=\min\left(t_{event}-t,\min_f\frac{R_f}{x_f}\right),\qquad R_f\leftarrow R_f-x_f\Delta t
$$

一条流结束后，其带宽可立即给其他流。按请求 ID 和分块结束位置，将 `send` 事件与各段 `network` 中的 `ids`、`end_tokens` 对齐，即可追踪单块的实际流量。将所有 `network` 事件中的各流速率乘以区间长度再求和，应等于 `metrics.payload_bytes`。同一请求的不同块也可能同时在传。

### 2.4 何时等待，何时重叠

设最后一条相关流传完的时刻为 E。KV 就绪时刻为 H，D 首次实际调度时刻为 S，首轮 Decode 计算耗时为 d。第一个输出间隔满足

$$
H_i=\max(F_i,E_i),\qquad
g_{i,1}=(H_i-F_i)+(S_i-H_i)+d_{i,1}
$$

因此首个间隔可以直接拆成三项，分别是传输尾部、D 等待时间和首轮计算。后续间隔由 D 的实时批次决定。请求的平均 TPOT 为从第一个 token 到最后一个 token 的时间除以输出长度减一。

字段 | 单位 | 核对方式
---|---|---
`requests[].queue_ms` | ms | 到达到 P 开始计算的等待，含等待 D 空槽
`requests[].transfer_tail_ms` | ms | KV 就绪时刻减首 token 时刻
`requests[].decode_wait_ms` | ms | KV 就绪到 D 首次调度的等待
`requests[].first_gap_ms` | ms | 首次交接后的输出间隔
`metrics.max_gap_ms.max` | ms | 全部请求的最坏单次输出间隔
`metrics.network_ms` | ms | 至少一条活动数据流的时间并集
`metrics.concurrent_ms` | ms | 至少两条活动数据流同时存在的时间
`metrics.overlap_request_ms` | 请求·ms | 各请求自身传输与其 Prefill 重叠时间之和，不可当成全局节省时间
`metrics.prefill_peak_bytes`、`decode_peak_bytes` | B | 各池实算轮次中的单卡最大显存

## 3. 在双约束下搜索 P/D 配比

固定总卡数 N，每个 P 实例占用 cₚ 张卡，每个 D 实例占用 cᴅ 张卡。枚举两端正整数实例数量和候选并发，默认恰好使用全部卡。配置 `allow_unused=true` 时可让部分卡闲置。各型号库存可用 `prefill_card_limit` 和 `decode_card_limit` 分别设上限。

$$
n_P c_P+n_D c_D=N,\qquad n_P,n_D\ge 1
$$

按请求到达顺序排队。为每个请求选择空闲且保留缓存数最少的 P，并在最少驻留请求的 D 预留槽位。D 满载时在 P 之前等待。P 完成最后一块后可开始下一请求，直至 `source_slots` 被未传完的请求占满。D 在每轮边界接纳所有就绪请求，已完成请求立即释放槽位。每轮显存按驻留请求的完整提示或生成上界预留页数。

若输出长度为 O，整个回放从首次到达到最后完成经历 T 秒，搜索目标为

$$
\max\frac{\sum_i O_i}{T},\quad
\max_i TTFT_i\le L_F,\quad
\max_{i,j}g_{i,j}\le L_D
$$

只输出一个 token 的请求没有输出间隔。输入吞吐为提示 token 总数除以 T，输出吞吐包括首 token。回放包含启动和排空，最大值只针对给定候选、到达轨迹和调度策略。默认按输出吞吐降序，同吞吐取平均 TTFT 更低者。

## 4. 复现四卡算例

[配置 JSON](https://github.com/taishan1994/IFSim/blob/main/examples/serving/pd-b200-h200.json) · [枚举脚本](https://github.com/taishan1994/IFSim/blob/main/examples/serving/pd_search.py) · [24 组结果 CSV](https://github.com/taishan1994/IFSim/blob/main/examples/serving/pd-b200-h200.csv)

BF16 权重和缓存，理想 Roofline，单实例单卡。总计 16 个请求，每个请求 8192 输入和 128 输出。每完成一个请求，就从等待的模拟客户端中补一个，直至发满 16 个。下表的 4 个方案都使用 8 个闭环客户端，每个 D 实例有 4 个槽位。

配比 | 发送方式 | 最长 TTFT (ms) | 平均 TPOT (ms) | 最大间隔 (ms) | 输出 token/s | 双约束
---|---|---:|---:|---:|---:|---
1P + 3D | 分块 | 1639.57 | 11.15 | 24.20 | 436.73 | 通过
1P + 3D | 整段 | 1639.57 | 11.24 | 38.24 | 434.81 | 超时
2P + 2D | 分块 | 819.78 | 11.43 | 30.72 | 521.51 | 超时
2P + 2D | 整段 | 819.78 | 11.55 | 49.74 | 516.58 | 超时

最优可行方案共耗时 4.689408 s。输入 16 × 8192 = 131,072 token，输出 16 × 128 = 2048 token。P 端忙碌时间占 69.93%，D 端平均为 83.56%。在 2P + 2D 分块方案中，多个流同时传输约 221.38 ms，交接时需要重新分带宽。

```bash
python -m ifsim search examples/models/qwen3.8-27b --pd examples/serving/pd-b200-h200.json --device h200 --cards 4 --batches 2 4 --pd-concurrencies 4 8 --prompt 8192 --output 128 --prefill-chunk-size 2048 --max-ttft-ms 2000 --max-tpot-ms 30 --limit 12
python examples/serving/pd_search.py
```

第一条命令只返回流水模式下满足 SLO 的候选。第二条保留两种模式的全部结果，包含违约原因所需的延迟数据。

```python
from ifsim import DEVICES, Model, PDConfig, Plan, Request, predict, search

model = Model.from_hf("examples/models/qwen3.8-27b")
pd = PDConfig(prefill_device="b200", prefill_plan=Plan(), request_count=16,
              bandwidth_gbs=50, send_gbs=40, receive_gbs=40, startup_us=2)
rows = search(model, 4, pd=pd, device=DEVICES["h200"],
              batches=[2, 4], pd_concurrencies=[4, 8],
              prompt=8192, output=128, prefill_chunk_size=2048,
              max_ttft_ms=2000, max_tpot_ms=30)
for r in rows:
    print(r.pd.prefill_instances, r.pd.decode_instances, r.input_tps, r.output_tps)

# 显式到达轨迹会替代合成请求数。此时不设闭环并发。
r = predict(model, Plan(batch=4), pd=pd, device=DEVICES["h200"],
            requests=[Request("A", 8192, 128), Request("B", 2048, 64, 20)],
            prefill_chunk_size=2048, target_ttft_ms=2000, target_tpot_ms=30)
print(r.joint_slo, r.metrics["max_gap_ms"])
```

## 5. 参数和适用边界

- `predict` 和 `analyze` 使用配置中的 `prefill_instances`、`decode_instances`。在 `search` 中由总卡数推导配比。P 布局固定在 `prefill_plan`，D 使用常规 Plan 和设备参数。可枚举 D 的 TP、PP、CP、PCP、DCP，分块大小、Split-KV 及 DSA 融合选项。
- 本页示例使用 DP=EP=1，P 每次处理一条提示。多 DP、EP 和 P 端动态合批见[进阶模型](pd-resources.md)。D 的 batch 是每个副本每个 EP 位置的驻留上限，受 `max_num_batched_tokens` 限制。外层并发用 `concurrency` 或 `pd_concurrencies`。没有并发限制时，合成请求同时到达。
- 两池模型和精度相同，设备、池内拓扑和执行配置可不同。`prefill_topology` 和 `prefill_profile` 作用于 P，常规 `topology` 与 `execution_profile` 作用于 D。硬件感知模式下，缺少内置执行配置的设备需提供对应参数。
- 传输按流式读、发、写的带宽瓶颈计价，计算与 DMA 可并行。本页使用默认分块发送，只有传输流之间共享 HBM。可以[开启逐层发送与计算争用](pd-resources.md)。尚未模拟链路重传、有限 DMA 队列、页表重建耗时、跨精度转换或预测式抢占。
- 该路径与[已有前缀同步导入](kv-reshard.md)分别使用。固定时长的稳态上限仍可用[简化分离公式](scenarios.md)估算。本文数值均为纯理论场景推演，未使用 GPU 实测数据。
