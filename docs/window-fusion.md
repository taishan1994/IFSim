# 滑动窗口 MLA 与 DSA 跨查询融合

**窗口决定可以看多远，Top-K 决定每行选多少，跨查询融合决定相邻行共用多少次读取。** 三者改变的工作量不同。以 4096 窗口、Top-2048 的 B200 示例为例，16 行融合把 Prefill 主核的加载行数从 143.29 亿降到 9.02 亿，同时把填充配对数从 143.92 亿增加到 147.75 亿。Decode 每请求每轮只有一个查询，融合行数不会改变其 TPOT。

## 一分钟复算

以下命令在仓库根目录运行。脚本读取本地 DeepSeek-V3.2 配置，窗口和位置分布均为人为设定的分析情景。模型本身的上下文上限仍生效。

```bash
ifsim predict examples/models/deepseek-v32 --device b200 --tp 8 --quant fp8 --prompt 8192 --output 1024 --block 16 --performance-model hardware_aware --attention-backend split_kv --kv-splits 16 --sliding-window 4096 --dsa-layout recent --dsa-fusion 16 --exact-decode
```

```python
from ifsim import DEVICES, Model, Plan, predict, sensitivity

m = Model.from_hf("examples/models/deepseek-v32")
p = Plan(tp=8)
opts = dict(device=DEVICES["b200"], quant="fp8", prompt=8192, output=1024,
            block=16, performance_model="hardware_aware", attention_backend="split_kv",
            kv_splits=16, sliding_window=4096, dsa_layout="recent")
r = predict(m, p, dsa_fusion=16, exact_decode=True, **opts)
print(r.ttft_ms, r.tpot_ms, r.prefill_work["attention_fusion_saved_rows"])
print(sensitivity(m, p, "dsa_fusion", [1, 4, 8, 16, 32, 64], **opts))
```

| Python 参数 | CLI | 默认与含义 |
| --- | --- | --- |
| `sliding_window` | `--sliding-window` | None 继承 HF 设置，0 关闭窗口，正整数包含当前行 |
| `dsa_layout` | `--dsa-layout` | 默认 scattered，具体位置情景见下表 |
| `dsa_sinks` | `--dsa-sinks` | 默认 4，仅 sink_recent 使用，保留窗口内较早的位置 |
| `dsa_fusion` | `--dsa-fusion` | 默认 1，同一请求的 Prefill 查询分组行数 |
| `dsa_fusion_sizes` | `--dsa-fusion-sizes` | search 专用，与固定行数互斥 |

`ideal` 可核算窗口截断后的逻辑工作量。位置分布与融合需要 DSA 模型并指定 `flash`、`paged` 或 `split_kv`。这些路径沿用[原分块模型](latent.md)的投影、量化和分区归约。未配置窗口、默认融合 1 时沿用原有分析方式。

## 1. 窗口如何改变 MLA 和索引器

设每请求已有 h 行历史，本轮增加 q 行。窗口 W 包含当前 token，关闭时可取 h+q。新增行 i 从 1 开始，绝对位置从 0 开始，可见区间取左闭右开。

$$
V_i=[\max(0,h+i-W),h+i),\qquad n_i=\min(h+i,W)
$$

$$
C=\sum_{i=1}^{q} n_i,\qquad A=\sum_{i=1}^{q}\min(n_i,K)
$$

每请求每层索引器打分 C 个有效候选，选中 A 个索引。B 个请求、H 个本地查询头，密集 MLA 有 BHC 个有效配对，DSA 有 BHA 个。FP32 索引分数和入选分数、位置合计占 4BC+8BA 字节。索引器矩阵乘另按查询块和 KV 块对齐，不能直接用 A 代替 C。

**Prefill 重建。** 第一个查询最多读取 W−1 个历史位置，后续行不断向右移动。`latent_read` 读 min(h,W−1) 行，`kv_up` 每请求重建 q+min(h,W−1) 行。即使 q 大于 W，也要重建 q 个新增位置。例如 h=10，q=6，W=4，单行最多可见 4 个位置，6 行的可见并集却有 9 行。

**分块。** 查询块 i 到 j 的可见并集从 max(0,h+i−W) 到 h+j，右端不含。设并集长度为 R，Q 和 KV 块大小为 M、N。密集 MLA 或索引器按 M × N × ceil(R/N) 个位置计矩阵运算。滑窗左边界遮住的元素不计入有效 Softmax，跨块更新只统计与该行可见范围有交集的块。

**Decode。** 密集 MLA 的有效长度为 min(h+1,W)，DSA 再截到 K。当前压缩行来自片上，历史读取少一行。索引器仍扫描窗口内全部候选。分区上限根据截断后的主核长度计算，短窗口可能使 Split-KV 自动退化为单分区。W=1 时没有历史读取。

**显存与调度。** 采用可复用的环形缓存容量近似。已处理 S 行、每页 P 行时，每请求预留 ceil(min(S,W)/P) 页。地址查询按绝对位置跨页计数，访问次数可以大于预留页数。分页不模拟物理页重映射。静态和持续批次共用窗口约束，后者还受 `max_cache_pages` 限制。滑窗不与共享前缀同时使用，暂不支持不同层交替使用全局和局部窗口。

## 2. 稀疏位置比 Top-K 数量多提供了什么

以当前绝对位置 16、W=12、K=5 为例。可见位置为 5 到 16，所有具体布局都包含当前位置。表中 `sink_recent` 取 `dsa_sinks=2`。

| 布局 | 选中的绝对位置 | 假设 |
| --- | --- | --- |
| `compact` | 5, 6, 7, 8, 16 | 窗口开头的 K−1 行及当前行 |
| `recent` | 12, 13, 14, 15, 16 | 最靠近当前行的连续 K 行 |
| `sink_recent` | 5, 6, 14, 15, 16 | 窗口最早的若干行，余量分给最近位置 |
| `striped` | 5, 8, 11, 15, 16 | 最多四条带，按整数比例分配入选行与间隔 |
| `scattered` | 不指定具体位置 | 保守估计查询间无复用，只允许融合行数 1 |

当 K 不小于可见长度时，四种具体布局均取完整可见区间。`sink_recent` 的最早位置随窗口移动，不会永久保留序列最初的 token。`striped` 将 k 个入选位置分为 b=min(k,4) 带，第 j 带的半开区间相对于窗口左端为

$$
\left[\left\lfloor\frac{jk}{b}\right\rfloor+g_j,\left\lfloor\frac{(j+1)k}{b}\right\rfloor+g_j\right),\qquad g_j=\left\lfloor\frac{j(n-k)}{b-1}\right\rfloor
$$

单位置直接取当前行。分布是可复现的合成假设，未运行模型获取真实 Top-K。改变位置和窗口可能影响精度，Planner 不评估质量。

在 Decode 中，按位置排序后切分 KV 分区，去掉片上的当前行。每段对历史位置做整除 P 并去重，得到该分区读取的页表项数。不同分区可以重复查同一页。索引器查页和缓存写入查页另算。Prefill 主核读取重建后的行，不重复收取历史缓存查页费用。

## 3. 跨查询融合如何计费

仅对同一请求、同一 Prefill 块、同一个本地查询头的连续 G 行分组。每组 g 的各行位置列表为 Sᵢ，按升序合并去重得到 U。列表共用 KV，查询的掩码、最大值、归一化分母和输出仍独立。不同请求或不同 Chunk 之间不合并。

$$
U_g=\bigcup_{i\in g}S_i,\qquad R_{\mathrm{load}}=BH\sum_g |U_g|,\qquad R_{\mathrm{saved}}=BHA-R_{\mathrm{load}}
$$

$$
P_{\mathrm{pad}}=BHGN\sum_g\left\lceil |U_g|/N\right\rceil,\qquad F=2P_{\mathrm{pad}}(d+p+v)
$$

d、p、v 分别为非旋转键、旋转键和值维度。最后不足 G 行的组也按 G 行计矩形计算。每行只对有入选位置的 KV 块更新在线 Softmax。融合减少 L2 与共享内存重复加载，HBM 仍按整个请求块的唯一位置和 `l2_reuse` 估算。原始 Top-K 列表仍需读取。

### 手算一个会增加填充的例子

两个查询分别选中 {5,6,7,8} 和 {6,7,8,9}，KV 块长 N=4。

| 指标 | 独立计算 | 两行融合 |
| --- | ---: | ---: |
| 有效配对 | 8 | 8 |
| 加载 KV 行 | 8 | 5 |
| 填充配对 | 8 | 16 |
| 非空行与 KV 块交集数 | 2 | 3 |

融合后两个 KV 块分别装入 {5,6,7,8} 和 {9}。第一行只更新一次，第二行更新两次。读取减少 37.5%，矩形计算翻倍。是否值得融合取决于[资源耗时的最大值](execution.md)。

### 合并与掩码开销

假设输入位置已经按升序排列，流式归并。每组实际行数为 g，g>1 时，每个输入位置计 ceil(log₂ g) 次比较，每个并集位置另计 g 次掩码判断，按标量吞吐计时。掩码与位置暂存在 CTA 内，未将并集写回 HBM。BF16 单 CTA 共享内存预算为

$$
2[G(d+p)+N(d+p+v)]+4(N+G)+\lceil GN/8\rceil
$$

末两项为融合新增的 ID、游标和位掩码容量，G=1 时省略。配置硬件资源后，超出容量的候选被排除。本页采用 basic 模式。可另行启用[位置排序、随机读取与同步开销](dsa-costs.md)，寄存器溢出仍未建模。

## 4. 8 张 B200 的固定配置对照

运行 `python examples/models/deepseek-v32/window_fusion.py`，同目录生成 `b200-window-fusion.csv`。TP=8，单请求输入 8192、输出 1024，FP8 线性层、BF16 KV、页长 16、Split-KV 上限 16、`hardware_aware`。逐步计算 1023 次 Decode。以下结果均为理论值。

| 路径 | 窗口 | 融合行 | TTFT ms | TPOT ms | 每卡缓存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 密集 MLA | 全长 | 1 | 104.49 | 1.6306 | 617.63 |
| 密集 MLA | 4096 | 1 | 100.46 | 1.3716 | 274.50 |
| DSA compact | 全长 | 1 | 569.88 | 1.6694 | 754.88 |
| DSA compact | 4096 | 1 | 565.94 | 1.6597 | 335.50 |
| DSA recent | 4096 | 1 | 565.94 | 1.6597 | 335.50 |
| DSA recent | 4096 | 16 | 136.29 | 1.6597 | 335.50 |
| DSA sink_recent | 4096 | 16 | 136.41 | 1.6597 | 335.50 |
| DSA striped | 4096 | 16 | 136.71 | 1.6597 | 335.50 |

密集 MLA 为关闭索引字段的同结构消融。DSA 的 K=2048 小于 W=4096，窗口主要减少索引扫描与缓存，进入稳态后主核仍选 2048 行。固定 `recent` 继续扫描 G，得到下表。

| G | Prefill 主核 ms | 整模型 TTFT ms | 输出 tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 458.67 | 565.94 | 452.32 |
| 4 | 114.95 | 222.22 | 533.29 |
| 8 | 57.66 | 164.93 | 549.69 |
| 16 | 29.02 | 136.29 | 558.28 |
| 32 | 14.72 | 121.99 | 562.66 |
| 64 | 8.76 | 116.03 | 564.51 |

在这个相邻列表高度重叠的情景下，64 行是六个候选中 TTFT 最低的一档。该结论依赖位置重叠、已排序输入、资源吞吐和分块假设，不能据此确定真实模型的最优内核参数。

## 5. 搜索和排查

```bash
ifsim search examples/models/deepseek-v32 --device b200 --cards 8 --batches 1 --prompt 256 --output 8 --quant fp8 --block 16 --attention-backend split_kv --kv-split-sizes 1 4 --performance-model hardware_aware --sliding-window 128 --dsa-layout recent --dsa-fusion-sizes 1 8 --limit 3
```

搜索可同时枚举并行策略、Chunk Size、KV 分区和融合行数。全局请求数可能随 DP、EP 改变。只比较融合行数时用固定 Plan 的 `sensitivity`。连续批次仍按请求组分别计费，动态调度使用更新后的轮次耗时和页预算。

- `execution["attention"]` 记录窗口、布局与融合配置。`--kernel-details` 展示实际 CTA 数、共享内存、单次耗时和资源瓶颈。
- `prefill_work`、`chunk_report[].attention` 和 `timeline[].work` 中，`attention_kv_loaded_rows` 为实际加载行数，`attention_fusion_saved_rows` 为相对逐行加载节省的行数，`attention_fusion_ops` 为额外标量操作。
- 用 `attention_pairs` 和 `attention_padded_pairs` 核对有效配对与矩形计算。用 `attention_index_candidates` 和 `attention_index_selected` 区分窗口与 Top-K 的作用。
