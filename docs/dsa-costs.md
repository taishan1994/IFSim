# DSA 索引排序、随机访存与跨查询融合开销

分布式场景的全局 Top-K、位置归属、局部并集与最慢卡分析，见[分布式 DSA 算例](kv-reshard.md)。

在 [DSA 的位置分布和分组模型](window-fusion.md)上，单独计入三个成本。Top-K 后按位置排序，Gather 时读取不连续的 KV，最后比较每头独立归并与跨头共享列表。**位置排序和预生成列表属于串行算子，访存延迟与带宽属于同一内核的竞争瓶颈，同步等待另行相加。**

默认 `presorted`、`basic`、事务粒度和延迟均为 0，保留 v1.11.0 的结果。新参数需要带 `index_topk` 的模型并启用 `flash`、`paged` 或 `split_kv`。全部公式可在 CPU 上复算。

## 快速使用

以下情景固定 8 张 B200、TP=8、单请求输入 8192、输出 1024。使用 FP8 线性层、BF16 KV、16 token 一页、窗口 4096、Top-2048、16 行融合和最多 16 个 KV 分区。索引位置用 `recent` 合成。

```python
from ifsim import DEVICES, Model, Plan, predict, sensitivity

m = Model.from_hf("examples/models/deepseek-v32")
p = Plan(tp=8)
opts = dict(device=DEVICES["b200"], quant="fp8", kv_dtype="bf16", block=16,
            prompt=8192, output=1024, sliding_window=4096,
            performance_model="hardware_aware", attention_backend="split_kv",
            kv_splits=16, dsa_layout="recent", dsa_fusion=16,
            dsa_sort="radix", dsa_transaction_bytes=256,
            dsa_gather_latency_ns=200, dsa_gather_parallelism=256,
            dsa_fusion_mode="materialized", dsa_barrier_ns=10)
r = predict(m, p, exact_decode=True, **opts)
print(r.ttft_ms, r.tpot_ms, r.prefill_ms.get("index_sort", 0))
print(r.prefill_ms.get("dsa_union", 0), r.prefill_work["attention_workspace_bytes"])
print(sensitivity(m, p, "dsa_gather_parallelism", [16, 64, 256], **opts))
```

**256 字节、200 ns、256 段和 10 ns 都是情景输入。** 它们分别控制对齐粒度、每批不连续读取的等待时间、可并发读取的段数和每次同步耗时。没有使用 GPU 实测值，也不将这些数值当作 B200 的硬件规格。

| Python 参数 | CLI | 默认值和范围 |
| --- | --- | --- |
| `dsa_sort` | `--dsa-sort` | presorted、bitonic、radix，默认 presorted |
| `dsa_transaction_bytes` | `--dsa-transaction-bytes` | 默认 0 跳过对齐，开启时取 2 的整数次幂 |
| `dsa_gather_latency_ns` | `--dsa-gather-latency-ns` | 默认 0，非负 |
| `dsa_gather_parallelism` | `--dsa-gather-parallelism` | 默认 1，正整数，设置延迟时应一起指定 |
| `dsa_fusion_mode` | `--dsa-fusion-mode` | basic、streaming、materialized，默认 basic |
| `dsa_barrier_ns` | `--dsa-barrier-ns` | 默认 0，非零值用于 streaming 和 materialized |
| `dsa_fusion_modes` | `--dsa-fusion-modes` | 搜索模式列表，与固定模式互斥 |

## 1. 从分数筛选到位置排序

`index_score` 对窗口内有效候选打分，`index_topk` 选出 K 个位置并输出 FP32 分数与 int32 ID。接下来的 `index_sort` **只重排 ID**，主注意力使用位置重新计算分数。假设无需截断时位置天然有序，K=1 也无需排序。`presorted` 假设上游已提供按位置排序的列表。

设 B 为同形状请求数，h 为历史长度，q 为新增查询行数，W 为包含当前位置的窗口。无窗口时令 W=h+q。实际需要排序的行数 R 与条目数 X 为

$$
R=B\sum_{i=1}^{q}\mathbf{1}_{\min(h+i,W)>K>1},\qquad X=RK
$$

### Bitonic 共享内存排序

每行填充至 2 的幂，补位用哨兵。令 D 为网络层数，E 为全部比较交换次数。

$$
l=\lceil\log_2 K\rceil,\quad P=2^l,\quad D=l(l+1)/2,\quad E=RPD/2
$$

每次比较交换计一次比较、两次选择。标量工作量 3E，HBM 与 L2 各读写 8X 字节，共享内存流量 16E+8X 字节。单 CTA 占 4P 字节，超过硬件配置上限时剔除。没有额外全局排序缓冲。

### Radix 四轮基数排序

按 uint32 ID 的四个字节依次稳定排序。每轮按每项 4 次操作和每行 255 次直方图前缀累加近似，标量成本为 4(4X+255R)。每轮读一次、写一次 ID，四轮 HBM 与 L2 流量各为 32X 字节，共享内存流量为 4(16X+2048R)。直方图占 1024 字节共享内存，额外全局缓冲占 4X 字节，与原列表交替使用。

例如本页 Prefill 前 2048 行无需筛选，余下 R=6144 行各排序 2048 项，共 12582912 项。Radix 的单层额外工作区为 **48 MiB**，四轮读写共 384 MiB。工作区跨层复用，流量按 61 层累加。Decode 仅处理一个查询，进入稳态后每层排序 2048 项。

## 2. 随机访存如何影响时间

### 按连续位置段核算传输

每组查询先取排序后的位置并集，将相邻位置合成连续段。Prefill 读取已展开的 KV，行宽为 2(d+p+v) 字节。Decode 从缓存读取压缩行，行宽为 (r+p)w 加分组比例因子，排除片上的当前行。不同 Split-KV 分区独立发起读取。分页 Decode 再按物理页边界切段，每页基址假设对齐。页表访问独立计入原有页表流量。

当传输粒度为 T，行宽为 b，位置区间为 [a,z)，实际按完整事务传输的字节和额外字节为

$$
B_T=T\left(\left\lceil\frac{zb}{T}\right\rceil-\left\lfloor\frac{ab}{T}\right\rfloor\right),\qquad \Delta B=B_T-(z-a)b
$$

例如 T=256，BF16 展开行宽 640 字节。连续两行从位置 0 开始正好读取 1280 字节。位置 0 和 2 分离时，两段各读 768 字节，总计 1536 字节。`scattered` 截断后没有具体位置，按每行单独发起、独立对齐估算。其他布局按合成的绝对位置计算。

L2 对每次加载累计额外字节。HBM 对必需读取的额外字节计一次，对其余部分按 1−ρ 计费，ρ 为 `Scenario.l2_reuse`。Prefill 的必需位置按同一请求块、同一头去重，Decode 则跨查询头共享。额外字节增加资源占用，不增加 KV 常驻容量。

### 用并发段数估计等待

设一次主核调用全部 CTA 共发起 J 个连续段，每批最多处理 M 段，延迟为 λ 纳秒。该项模拟并发访存的限制，粒度和延迟可以分别启用。

$$
t_{\mathrm{gather}}=\left\lceil J/M\right\rceil\lambda/1000\quad(\mu s)
$$

$$
t_{\mathrm{roof}}=\max(t_{\mathrm{tensor}},t_{\mathrm{scalar}},t_{\mathrm{SFU}},t_{\mathrm{HBM}},t_{\mathrm{L2}},t_{\mathrm{SMEM}},t_{\mathrm{gather}})
$$

带宽项已包含对齐后的字节。Gather 等待与带宽取最大值，避免把同一批加载的资源时间相加。M 是设备级并行段数假设，已包含可并发程度，不再除以 Decode 的 CTA 利用率。模型没有模拟实际地址、TLB 命中、内存通道分布或硬件预取。

## 3. 归并与掩码由谁生成

设 H 为本地查询头数，G 为每组最多查询行数。每请求共有 F=ceil(q/G) 组。组 g 含实际行数 rᵍ、入选条目数 Aᵍ 和并集大小 Uᵍ。令 A 和 U 分别为各组 Aᵍ、Uᵍ 的和，掩码字节和每请求的合并工作量为

$$
D=\sum_g\left\lceil r_g U_g/8\right\rceil,\qquad C=\sum_{g:r_g>1}\left(A_g\lceil\log_2 r_g\rceil+r_g U_g\right)
$$

| 计费项 | basic | streaming | materialized |
| --- | --- | --- | --- |
| 列表归并与生成掩码 | BHC | BHC | 独立算子 BC |
| 主核额外掩码判断 | 不单计 | 每头每行检查并集位置 | 同 streaming |
| 列表与掩码暂存流量 | 不单计 | 每个本地头分别计 | 每请求计一次 |
| 额外全局并集工作区 | 0 | 0 | B[4U+D+4(F+1)] 字节 |
| 同步等待 | 不单计 | 主核内 | `dsa_union` 内 |

`streaming` 保留每头流式归并。`materialized` 先由 `dsa_union` 读取原始 4BA 字节索引，写出并集 ID、按组打包的掩码和 F+1 个 int32 偏移量。主核读取该输出，替换原始列表读取。共享列表限同请求同 TP 分片，仍按每个头独立进行 Softmax 和加权聚合。G=1 或 Decode 不启动额外融合路径。

令 O 为执行归并的主体数，流式时 O=BH，预生成时 O=B。暂存读写近似 2O(4U+D+4A) 字节。额外掩码判断为 BH × Σ rᵍUᵍ 次。每个 KV 块计两次同步，采用每 SM 同时处理一个归并 CTA、每波按最长组等待的假设。N 为 KV 块长，S 为 SM 数，β 为每次同步的纳秒数。

$$
t_{\mathrm{sync}}=2\left\lceil OF/S\right\rceil\max_g\left\lceil U_g/N\right\rceil\beta/1000\quad(\mu s)
$$

没有硬件配置时假设一波完成。等待时间按依赖关系加在相应内核的 Roofline 时间之后。串行的 Radix、并集缓冲和 Split-KV 临时结果按最大值复用。单次 Attention 与索引器的整体时间还包括索引投影、打分、Top-K、排序、可选的并集构建、主核与可选的分区归约，各自只计一次。

## 4. B200 十组理论对照

运行 `python examples/models/deepseek-v32/dsa_costs.py`，结果写到同目录的 `b200-dsa-costs.csv`。下表使用相同的 61 层模型和 1023 次逐步 Decode。Bitonic 与 Radix 分别相对第一行启用。后续从 Radix 逐项增加成本，最后三行均相对流式加同步的情景改变一项。

| 情景 | TTFT ms | TPOT ms | 输出 tok/s |
| --- | ---: | ---: | ---: |
| v1.11 默认成本 | 136.291 | 1.65975 | 558.28 |
| Bitonic | 146.576 | 1.66142 | 554.65 |
| Radix | 139.481 | 1.66027 | 557.15 |
| Radix 加 256 B 对齐 | 139.481 | 1.66027 | 557.15 |
| 再加每批 200 ns、256 段并行 | 139.481 | 1.66027 | 557.15 |
| 再计流式归并暂存与掩码检查 | 142.617 | 1.66027 | 556.20 |
| 流式再加 10 ns 同步 | 144.872 | 1.66027 | 555.52 |
| 改为跨头共享并集 | 140.151 | 1.66027 | 556.94 |
| 改为 striped 布局 | 145.295 | 1.66027 | 555.39 |
| 并行段数降到 16 | 144.872 | 3.28831 | 291.84 |

三处差异可用明细复核。

1. **排序**。Bitonic 预填充增加 10.285 ms，Radix 增加 3.190 ms，后者需要额外 48 MiB。两种算法的比较受共享内存和标量吞吐假设影响。
2. **额外读取**。recent 对齐额外产生 47972352 字节 L2 流量。默认复用率为 1，去重后必需位置恰好对齐，HBM 额外流量为零。将并行段数降到 16 后，Decode 的 Gather 等待成为瓶颈。
3. **归并**。流式同步累计 2.255 ms。共享并集的独立内核含同步共 0.670 ms。该例中多个本地头能复用列表，抵消了写回全局缓冲的成本。这些结果不预测某个真实内核必然更快。

## 5. 搜索与核对

```bash
ifsim search examples/models/deepseek-v32 --device b200 --cards 8 --batches 1 --prompt 8192 --output 1024 --quant fp8 --block 16 --performance-model hardware_aware --attention-backend split_kv --kv-splits 16 --sliding-window 4096 --dsa-layout recent --dsa-fusion-sizes 4 16 --dsa-fusion-modes streaming materialized --dsa-sort radix --dsa-transaction-bytes 256 --dsa-gather-latency-ns 200 --dsa-gather-parallelism 256 --dsa-barrier-ns 10
```

`search` 同时搜索并行策略和融合参数，检查全局请求数后再比较。固定 TP 时可以用 `sensitivity` 单独扫描排序、事务粒度、并行段数和同步参数。默认 Decode 采用代表性位置计时，跨 K 或跨页细节用 `--exact-decode` 核对。

- `prefill_ms` 和 `decode_ms` 中的 `index_sort`、`dsa_union` 为可选算子。`chunk_report[].index_ms` 包括打分、筛选和排序，`attention_ms` 包括并集构建、主核与归约。
- `prefill_work`、`decode_work` 和持续调度 `timeline[].work` 中的 `attention_sort_items`、`attention_sort_bytes`、`attention_union_bytes` 是累计值，`attention_workspace_bytes` 取峰值。
- `attention_gather_segments`、`attention_gather_hbm_extra`、`attention_gather_l2_extra`、`attention_gather_latency_us` 用于检查离散访问。`attention_fusion_mask_ops`、`attention_fusion_smem_bytes`、`attention_fusion_stall_us` 用于检查融合开销。
- 开启 `--kernel-details` 可看单次内核的 `resource_us` 与 `dominant`。同步已包含在 `us` 中，Gather 延迟已参与最大值计算。汇总时仅按 `us × count` 计本地时间，再加入通信。
