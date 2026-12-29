# MLA 与 DSA 分块建模及 B200 对照

**稀疏注意力减少的是主注意力配对数。** DSA 仍要扫描候选索引键，还要生成、筛选和读取位置列表。Prefill 时不同查询的列表能否复用，会显著影响流量。Decode 时上下文越长，索引器占比可能越高。本页从单层单卡分片推到整模型，全部为理论情景。

## 如何选择路径

通用 Planner 根据 HF 配置中的 `kv_lora_rank` 启用 MLA，再根据 `index_topk` 启用 DSA。默认 `attention_backend="ideal"` 保留[原 MLA](mla.md) 和[原 DSA](dsa.md) 的逻辑近似。下列三个后端使用本页公式。

| 后端 | 新增计算 |
| --- | --- |
| `flash` | 因果分块、在线 Softmax、压缩行与索引行分别计费 |
| `paged` | 在 flash 上计页表容量、索引扫描与主核的页表读取 |
| `split_kv` | 在 paged 上为 Decode 分区，并在潜在空间归约 |

```python
from ifsim import DEVICES, Model, Plan, predict, sensitivity

m = Model.from_hf("examples/models/deepseek-v32")
p = Plan(tp=8)
options = dict(device=DEVICES["b200"], quant="fp8", kv_dtype="bf16",
               prompt=8192, output=1024, block=16,
               performance_model="hardware_aware", attention_backend="split_kv",
               kv_splits=16, dsa_layout="compact")
r = predict(m, p, exact_decode=True, **options)
print(r.ttft_ms, r.tpot_ms, r.decode_ms["index_score"], r.decode_ms["mla_decode"])
print(sensitivity(m, p, "index_top", [512, 1024, 2048, 4096], **options))
```

`sensitivity` 中的 `index_top` 只改变理论 K 值，不评估模型质量。`dsa_layout` 可比较 `compact` 与 `scattered`。命令行固定 TP 使用下面的命令。改用 `search` 时删除 `--tp 8` 和 `--kv-splits 16`，换成 `--cards 8 --batches 1 --kv-split-sizes 1 4 8 16`。搜索还会改变并行策略，比较前检查全局请求数。

```bash
ifsim predict examples/models/deepseek-v32 --device b200 --tp 8 --prompt 8192 --output 1024 --quant fp8 --kv-dtype bf16 --block 16 --attention-backend split_kv --kv-splits 16 --dsa-layout compact --performance-model hardware_aware --exact-decode
```

## 1. 先确定一层的张量

下文用 B 表示同形状请求数，h 表示每请求已有历史，q 表示本轮新增查询数，t=Bq。表中数值来自仓库的 DeepSeek-V3.2 示例，TP=8。

| 记号 | 含义 | 数值 |
| --- | --- | ---: |
| H | 本地查询头数 | 128 / 8 = 16 |
| r | KV 压缩维度 | 512 |
| p | 解耦 RoPE 维度 | 64 |
| d、v | 非旋转 QK 维度、值维度 | 128、128 |
| I、D | 索引头数、每头维度 | 64、128 |
| K | 每行最多选取的位置 | 2048 |
| M、N | Q 和 KV 分块大小 | 64、64 |

缓存跨 TP 复制，每位置每层在每卡只保存一份压缩向量和旋转键。BF16 MLA 占 2 × (512+64) = 1152 字节，DSA 另存索引键 2 × 128 = 256 字节，共 1408 字节。Top-K 不会缩小常驻缓存。FP8 或 INT8 分组缓存按压缩行和索引行分别向上取整，每组一个 2 字节比例因子。组长 128 时总计 576+10+128+2 = 716 字节。

## 2. MLA 的两条计算路径

### Prefill 先重建再计算

`q_down → q_up` 和 `kv_down` 生成查询、压缩向量与旋转键。`cache_store` 写新增行。已有历史经 `latent_read` 读出，`kv_up` 将 h+q 行全部重建为各头 K 的非旋转部分和 V。每个新 Chunk 均重新展开历史。设隐藏层宽度为 E，查询低秩维度为 a，则各矩阵乘的逻辑 FLOPs 如下。

| 算子 | 逻辑 FLOPs |
| --- | --- |
| q_down、q_up | 2tEa 与 2taH(d+p)，无低秩查询时直接 2tEH(d+p) |
| kv_down | 2tE(r+p) |
| kv_up | 2B(h+q)rH(d+v) |
| out | 2tHvE |

第 i 行从 1 开始编号，候选数为 h+i。因果有效配对和矩形填充配对分开统计。第 j 个 Q 块可看到的最长前缀为 h+min(jM,q)。

$$
C=qh+\frac{q(q+1)}{2},\quad T=\sum_{j=1}^{\lceil q/M\rceil}\left\lceil\frac{h+\min(jM,q)}{N}\right\rceil
$$

$$
P=BH C,\quad P_{\mathrm{pad}}=BH MNT,\quad F_{\mathrm{prefill}}=2P_{\mathrm{pad}}(d+p+v)
$$

每个 Q 块按前缀长度加载展开的 K、V。BF16 下加载总字节为 2BH(d+p+v) 乘所有前缀长度之和。必需读取仅计 h+q 行，多余加载按 [L2 复用率](execution.md) 分摊。DSA 在此处改为下文的稀疏列表，仍保留完整 `kv_up` 成本。

### Decode 直接使用压缩向量

`absorb_q` 把非旋转查询从 d 维变为 r 维。`mla_decode` 用 r+p 维打分、用同一压缩向量的 r 维聚合，最后 `expand_v` 变为 v 维。分别消耗 2BHd r、下式的核心工作量和 2BHr v。

$$
L=h+1,\quad L_i=\lfloor(i+1)L/s\rfloor-\lfloor iL/s\rfloor,\qquad F_{\mathrm{decode}}=2BH(2r+p)N\sum_{i=0}^{s-1}\lceil L_i/N\rceil
$$

分块路径包含当前 token。当前压缩行在片上，缓存写入独立计费。密集 MLA 从历史读取 h 行，每个查询头加载一次，理想复用时 HBM 只需一份。共享内存也只搬运一份 K 与 V 共用的压缩行。

有效分区 s 受 ceil(L/N) 限制。每个分区输出 r 维 FP32 分子、局部最大值与分母，因此工作区为 **4BHs(r+2)** 字节，单分区为零。`split_kv_reduce` 按[在线归约公式](attention-backends.md)合并，再做一次 `expand_v`。例如 s=16 时占 526336 字节，各层复用。主核以 min(1,BHs/饱和CTA数) 调整并行度，归约独立计时。

## 3. DSA 先扫候选，再计算稀疏列表

### 索引器

`index_query`、`index_key`、`index_weight` 在每个 TP 分片复制，分别投影到 ID、D 和 I 维。每个候选先做 I 个点积，再经过 ReLU、头权重乘法和求和。

$$
z_{ij}=\sum_{u=1}^{I}w_{iu}\max(0,Q_{iu}\cdot K_j),\qquad F_{\mathrm{score}}=2BIDMNT
$$

Decode 时索引器取 M=1，仍扫全部 h+1 个位置。按有效候选另计 BC(3I−1) 次标量操作。每个 Q 块扫描一次历史索引键，新增键按 BF16 输入。分数只按因果有效位置以 FP32 写出，占 4BC 字节。分数矩阵按有效行紧凑存放。

### Top-K 和稀疏主核

$$
n_i=h+i,\qquad k_i=\min(n_i,K),\qquad A=\sum_{i=1}^{q}k_i
$$

`index_topk` 读取 4BC 字节，输出 8BA 字节的 FP32 分数和 int32 位置。使用堆筛选的比较次数近似，每个需要筛选的行计 (n−k)+n × (floor(log₂ k)+1)，不截断时比较次数为零。该近似保留读写，不等同于某种 GPU 排序实现。主核额外读取 4BA 字节的位置列表，头间重复读取纳入 L2。

- **Prefill** 每个查询头按每行自己的列表加载，实际配对 BHA，填充配对 BHN × Σ ceil(kᵢ/N)。不假设相邻查询共享计算块。
- **Decode** 把 MLA 公式中的 L 改为 min(h+1,K)。假设当前 token 入选，因此从历史读取 L−1 条压缩行。索引器依然读取 h 条索引行。
- **显存** 同时考虑分数和筛选输出。缓存、页表、索引工作区和 Split-KV 临时结果分别核算。混合批次按各请求的历史与查询长度计数。

例如 h=8192、B=1、K=2048。索引器有 8193 个候选，历史索引读取 8192 × 256 = 2097152 字节，主核历史读取 2047 × 1152 = 2358144 字节。两者合计 4455296 字节，密集 MLA 则读 9437184 字节。以上为一层的必需历史读取，未加页表、输出和投影。

### 未开启融合时的两种基准布局

| `dsa_layout` | Prefill 可复用行 | Decode 的历史页表访问 |
| --- | --- | --- |
| `scattered` 默认 | 假设查询间无法复用，按 A 次加载 | 截断时每分区取选中历史数与全部历史页数的较小值 |
| `compact` | 假设前 K−1 个位置与当前行组成嵌套列表，必需行数 min(h,K−1)+q | 选中历史从位置 0 连续排列，按分区实际跨页数计算 |

两种布局都保留同样的计算量和 L2 加载量。`compact` 的重复加载按 `l2_reuse` 计入 HBM，设为 0 后复用收益消失。索引器查页、压缩历史重建查页和当前缓存写入查页另计。页表每条默认 4 字节。实际位置由模型输入决定，这两个情景用于检查敏感性，无法从模型配置推断真实命中率。

## 4. 固定 TP=8 的整模型对照

运行 `python examples/models/deepseek-v32/latent_backends.py` 生成同目录的 `b200-latent.csv`。使用 8 张 B200、FP8 线性层量化、BF16 KV、单请求、输入 8192、输出 1024、页长 16、`hardware_aware`，逐步平均 1023 次 Decode。密集 MLA 对照将同一配置的三个索引字段置零，其他模型结构不变。它是消融实验，未评估精度。

| 路径 | 分区 | TTFT ms | TPOT ms | 输出 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 密集 MLA | 1 | 104.49 | 5.6623 | 173.65 |
| 密集 MLA | 16 | 104.49 | 1.6306 | 577.68 |
| DSA compact | 1 | 569.88 | 2.6141 | 315.65 |
| DSA compact | 16 | 569.88 | 1.6694 | 449.58 |
| DSA scattered | 1 | 1303.29 | 2.6141 | 257.45 |
| DSA scattered | 16 | 1303.29 | 1.6694 | 340.08 |

16 分区时，DSA 将 61 层平均每步主核从 0.4902 ms 降至 0.1160 ms，但索引投影、打分与选择合计 0.4130 ms，抵消了节省。两种布局的 Decode 页表流量不同，本例未改变主导资源。Prefill 即使采用 compact，仍为每行分别加载稀疏列表，保留大量 L2 和共享内存流量。结果不代表真实 FlashMLA 或稀疏融合内核的性能。

## 5. 如何检查结果

- `prefill_work`、`decode_work` 和 `timeline[].work` 中的 `attention_index_candidates`、`attention_index_selected` 是所有层的候选和入选数。`attention_pairs` 还要乘本地查询头数。`history_read_bytes` 合计压缩行与索引行。
- `chunk_report[].index_ms` 含打分、筛选和可选的位置排序。CSV 中 `index_ms` 为完整索引器，还加上三项投影。`attention_ms` 计主核和分区归约。
- 开启 `--kernel-details` 查看 `kernels[].attention`。`us × count` 求和得到本地耗时，TP 通信在 `ops_ms` 中另列。对照混合批次时先核对 `work.local_ms`，再加通信得到整轮耗时。
- 单层 Python 接口 `latent_cost` 返回按算子名组织的工作量、资源时间和统计信息。矩阵投影、历史重建读取及缓存写入由 Planner 计价。[滑动窗口与跨查询融合](window-fusion.md)可单独开启。[排序、随机访存与融合成本](dsa-costs.md)可按情景启用。索引器专用低精度变换仍未模拟。
