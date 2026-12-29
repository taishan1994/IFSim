# 分片 KV 迁移、嵌套 Split-KV 与 MLA 并行

同一条请求可以先按位置把 KV 分到多张卡，再让每张卡把本地 KV 交给多个 CTA 处理。迁移时只复制持久缓存与递推状态。计算时先在卡内合并局部统计量，再在卡间归约。**调大卡内分区数不会增加跨卡 Softmax 消息长度，也不会改变常驻 KV 容量。**

所有时间均由模型形状、设备规格和显式情景参数推导。运行 [examples/distributed/sharded_kv.py](https://github.com/taishan1994/IFSim/blob/main/examples/distributed/sharded_kv.py) 可以复现下列迁移事件并重建 [B200 算例 CSV](https://github.com/taishan1994/IFSim/blob/main/examples/distributed/b200-sharded-kv.csv)。

## 物理卡、分片和本地分区

记每个 PP 阶段、每个 EP 位置的物理卡数为 G，每份历史的不同位置分片数为 K。DCP 在 TP 组内复用物理卡。

$$
G=TP\cdot CP\cdot PCP,\quad K=CP\cdot DCP
$$

每个位置由 G/K 张卡持有。GQA 的 TP 成员可能持有不同 KV 头，计算流量时须使用**单个 TP 成员的行宽**。MLA 的压缩潜向量由 TP 成员共享，因此 DCP 只需整除 TP。普通 GQA 还要求 DCP 整除每个 KV 头的 TP 复制数。

| 维度 | 决定的量 | 结果字段 |
|---|---|---|
| TP、CP、PCP | 同一阶段的物理传输通道数 | `execution.context.physical_lanes` |
| CP、DCP | 位置分片数 | `execution.context.kv_ranks` |
| G/K | 同一位置的物理持有者数 | `execution.context.kv_copies` |
| kv_splits | 每张卡的本地分区上限 | `execution.attention.splits` |
| 实际可用 Tile 数 | 实际本地分区数 | 内核明细 `attention.splits` |

## 迁移如何计算

同构 DP 副本或 EP 位置之间，按原有 TP、CP、PCP 所有权逐卡对应复制。设请求已执行 C 个位置，滑窗宽度为 W，保留 L=min(C,W) 行。无窗口时 L=C。位置 i 的所有者是 i mod K。只计算 [C−L,C) 中有效的行，窗口移动后，最长分片不一定在编号 0 的卡。

每个 PP 阶段分别定义 V 和 S。V 为该段所有全注意力层的每行 KV 字节之和，包含 MLA 潜向量、RoPE、DSA 索引键及量化 scale。S 为该段当前 TP 成员所有 GDN 层的卷积和矩阵状态。设各分片有效行数为 nⱼ。

$$
B_{critical}=\max_j(n_j)V+S
$$

$$
B_{total}=L V G/K+GS
$$

各物理通道并发复制，PP 阶段串行。最忙通道决定单阶段耗时，所有通道的实际字节相加决定总流量。按源端读取、链路发送、目的端写入顺序，使用单卡 HBM 带宽 H 和有效链路带宽 F。若目的端还要重建 E 字节的页表，则孤立传输时间为

$$
T=T_{startup}+\sum_{stage}\left(\frac{2B_{critical}+E}{H}+\frac{B_{critical}}{F}\right)
$$

每卡每页有 b 行，目标端为该请求预留 ceil(L/(Kb)) 页。禁止抢占时按计划上下文长度预留。源页在完成前保持锁定。目标端需同时容纳已有请求、迁入状态、权重和已分配的 CUDA Graph 池。DMA 排队和端口争用接入[并发迁移模型](concurrent-migration.md)，网络出口按组内同节点并发卡数保守分摊。各卡不等长时沿用最忙通道的资源占用上界。

### 手算 5 行 KV 的跨副本迁移

```python
from ifsim import DEVICES, Model, Plan, Request, ServingConfig, predict

model = Model(256, 2, 4, 2, 64, 512, 1024, 8192)
trace = [Request(str(i), 5, n) for i, n in enumerate([8, 1, 16, 1])]
r = predict(model, Plan(dp=2, cp=2, batch=2), device=DEVICES["b200"],
            block=4, attention_backend="paged", requests=trace,
            serving=ServingConfig("fixed", 16, dp_migration="balance", copy_overlap=1))
print(r.metrics["dp"]["events"][0])
```

两层、每层 2 个 KV 头、头维度 64、BF16，V=2 × 2 × 2 × 64 × 2=1024 字节。源端分布 [3,2]，每卡 4 行一页。

| 事件字段 | 结果 | 解释 |
|---|---:|---|
| `critical_bytes` | 3072 B | 最忙通道复制 3 行 |
| `bytes` | 5120 B | 总共复制 5 行 |
| `pinned_pages` | 1 | 每个源端成员保留 1 页 |
| `destination_stage.cache` | 4100 B | 目标端每卡 4096 B 加一个 4 B 页表项 |

`stage_total_bytes` 记录各阶段全组流量。每个事件的 link 时间片字节之和等于 `bytes`。不会复制临时 Softmax 缓冲，也不会把未使用的页尾当成有效载荷。

## CP 内嵌 Split-KV

Decode 时先确定最忙卡真正参与注意力的 KV 行数 R。全注意力按位置分片，DSA 按全局 Top-K 选中位置的所有者统计。设本地 KV Tile 宽度为 t，请求的分区上限为 s₀。

$$
s=\max(1,\min(s_0,\lceil R/t\rceil))
$$

令 B 为参与本次计算的请求数，h 为合并 DCP 查询后的本地头数，d 为 Value 宽度。吸收式 MLA 的 d 为 latent 维度。每个分区输出 FP32 最大值、分母和未归一化向量，单份状态为

$$
A=4Bh(d+2)
$$

1. 本地核发出 Bhs 个 CTA，按原有饱和 CTA 假设计价。每个分区读取 Q，所有分区合计扫描一次本地 KV。
2. s 大于 1 时，`split_kv_reduce` 读 sA 字节、写 A 字节。按最大值重标定分母和向量，保留 FP32 状态，不求倒数。
3. 先在 DCP 成员间交换 A(DCP−1) 字节，再在 CP 成员间交换 A × DCP × (CP−1) 字节。两者合计 A(K−1)，与 s 无关。
4. `cp_softmax_merge` 读取 KA 字节，只在此处计算最终归一化。K=1 时走单卡归约路径。分区只有一个时省略本地归约。

本地归约结束后复用临时缓冲。K 大于 1 时，统计量峰值为 A × max(K,s+1)，若 s=1 则为 KA。DCP 另外保留汇集的 Q。DSA 候选交换和状态归约依次执行，按工作区峰值计费。

## MLA、DSA 与 PCP、DCP

**Prefill** 保持 `cp_algorithm="ring"` 默认入口，实际路径显示为 `kv_shard`。PCP 按位置轮转分配本轮查询，最忙组有 ceil(n/PCP) 行。每个 PCP 组内按 CP 切分可见位置。有已缓存历史时，先用 `dcp_history_gather` 收齐本 CP 组内缺失的压缩历史与索引键，按 TP 本地头重建 K/V。最后用 `pcp_output_gather` 恢复查询顺序。当前只切分注意力与索引查询工作，保守保留完整的逐 Token 投影和 FFN。

**Decode** 保留 K 份位置分片。DCP 交换吸收后的查询，宽度为 latent+rope。每张卡处理的查询头数为总头数 × DCP / TP。PCP 成员重复执行 Decode，不重复计入请求吞吐。

**DSA** 对可见长度 L、选择上限 T，每个所有者最多提交 c=min(T,ceil(L/K)) 个候选。每个分数与 ID 共 8 字节。Decode 先执行 `dcp_topk_gather`，再执行 `cp_topk_gather`，每请求发送量合计 8c(K−1)。`cp_topk_merge` 确定全局 T 个位置后才计算注意力。Prefill 用 CP 替代此处的 K。无额外索引的 MLA 跳过这些步骤。

## 16 张 B200 搜索实例

```bash
python -m ifsim search examples/models/deepseek-v32 --device b200 --cards 16 --tp-sizes 2 --pp-sizes 1 --dp-sizes 1 --ep-sizes 2 --cp-sizes 2 --pcp-sizes 2 --dcp-sizes 2 --batches 1 --prompt 8192 --output 16 --prefill-chunk-size 4096 --quant int4 --attention-backend split_kv --kv-split-sizes 1 2 4 8 --system-topology node --attention-saturation-ctas 148 --json
```

DeepSeek-V3.2 示例使用 INT4 线性层、BF16 KV，TP=2、EP=2、CP=2、PCP=2、DCP=2。每个 EP 位置一个请求，全局两个请求。输入 8192，输出 16，Prefill 分两轮，按默认中点近似估计 Decode。假设 148 个 CTA 达到饱和。

| 本地分区上限 | MLA 主核 µs | 卡内合并 µs | 模型 TPOT ms |
|---:|---:|---:|---:|
| 1 | 9.239 | 0 | 1.545785 |
| 2 | 11.244 | 6.255 | 1.554044 |
| 4 | 17.750 | 10.424 | 1.564719 |
| 8 | 30.762 | 18.764 | 1.586071 |

四组 TTFT 都是 1301.343 ms。本例一分区已有 128 个 CTA。增加分区能更接近饱和，但也增加查询读取、FP32 局部写入和合并成本。本例中一分区最快。每层每卡 A=4 × 128 × 514=263168 字节，61 层的状态交换量恒为 263168 × 3 × 61=48159744 字节，索引候选交换另计 2998272 字节。

## 边界

- 同一部署内的副本使用相同分片度和布局。不同并行度的外部缓存可在请求入场时[重新分片](kv-reshard.md)。压缩传输和增量脏页复制尚未建模。
- 分片 DSA 支持合成位置分布与全局候选归并。可按[每卡本地位置](kv-reshard.md)计入排序、跨查询融合与随机访存。滑窗 GQA 仍使用独立 CP 组。
- 以上均为纯理论计算。链路启动、带宽分摊和饱和阈值属于情景假设，无法直接代表线上实测性能。
