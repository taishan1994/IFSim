# DeepSeek-V4.1-Flash 大算子理论计价

本页说明 IFSim 当前 DeepSeek-V4.1-Flash 部署模型如何把每个大算子拆成小算子，并将工作量转换为耗时。所有结果都是纯理论估计，未使用实测 Kernel 时间。

## 逐算子计算图

每张图可以点击放大或单独保存。横向箭头表示前后依赖，同列分支表示可独立准备的输入或计算，下一步等待分支汇合。共享资源可能限制并行度。图中还会列出融合内核的内部步骤，这些步骤没有独立启动成本。

- **读数范围**　数据来自 `pro6000-p0-operators.json`，分别为 C=1、8192 输入的静态 Prefill 与 C=10 参考批次的静态单步 Decode。每项均为全模型累计，按图下字段归类。未列读数的图解释融合步骤、可选路径或事件。请求级性能见[部署搜索](deepseek-v41-pro6000.md)。
- **时间函数**　R 表示一个内核在张量、标量与转换、显存、L2、共享内存和已配置特殊函数资源上的最大耗时。G(M,K,N) 是 M×K 乘 K×N 的 R，逻辑 FLOPs 为 2MKN，实际按可行 Tile 的填充和 Wave 利用率修正。B 为字节数，F 为操作数，A 为辅助操作数。带宽以 B/s 代入得到秒。
- **本卡维度**　T 为本轮处理行数，H=5120，h=16，D=512，位置维度 d=64，v=512，压缩比记作 c，因果位置 n 从 1 起。每卡索引头数 I=8，Di=128。f 和 s 分别为本卡路由和共享专家中间宽度，J=6T。图中计算遵循 IFSim 的 V4.1 双路注意力映射。
<!-- operator-cards -->

### 01　Embedding · 复制式查表

[![Embedding · 复制式查表](assets/v41-ops/embedding.svg)](assets/v41-ops/embedding.svg)

U 默认等于 T。简化模式 i、o 都为 0，详细模式索引 4 B、输出每元素 2 B。四卡各自查表，无归约。

静态累计 · Prefill **0.052527 ms**　｜　Decode **0.000064 ms**

对应字段 `embedding`

### 02　残差相加与 RMSNorm

[![残差相加与 RMSNorm](assets/v41-ops/norm.svg)](assets/v41-ops/norm.svg)

详细模式保留残差，并计 T 次倒平方根。融合后按一个内核计时，不能再加各中间步骤的读写。

静态累计 · Prefill **12.606549 ms**　｜　Decode **0.015389 ms**

对应字段 `add_norm`

### 03　Query · 低秩投影

[![Query · 低秩投影](assets/v41-ops/query.svg)](assets/v41-ops/query.svg)

Q-up 等待 Q-down，后者的结果也送给索引查询。KV-down 可以独立准备。

静态累计 · Prefill **6.940643 ms**　｜　Decode **0.464924 ms**

对应字段 `q_down`、`q_up`

### 04　滑窗 KV · 单头投影

[![滑窗 KV · 单头投影](assets/v41-ops/kv.svg)](assets/v41-ops/kv.svg)

每层一个共享 KV 头。RoPE 占 D 内的 64 维，归一化和旋转在图中标出逻辑位置，未单独计时。

静态累计 · Prefill **2.376885 ms**　｜　Decode **0.197132 ms**

对应字段 `kv_down`

### 05　DSA · 压缩与索引评分

[![DSA · 压缩与索引评分](assets/v41-ops/index.svg)](assets/v41-ops/index.svg)

KV 源层产生压缩行，c=2 时增加门控池化。索引源层更新查询与权重，I 为每卡 8 个索引头。

静态累计 · Prefill **1.747977 ms**　｜　Decode **0.187317 ms**

对应字段 `compress_kv`、`compress_gate`、`compress_pool`、`index_query`、`index_key`、`index_weight`、`v41_score`

### 06　DSA · 跨卡归约与位置选择

[![DSA · 跨卡归约与位置选择](assets/v41-ops/select.svg)](assets/v41-ops/select.svg)

仅 8 个索引源层打分。第 20 层发布候选块，k=min(512, floor(n/c))，后续非源层复用位置。

静态累计 · Prefill **21.250919 ms**　｜　Decode **0.054908 ms**

对应字段 `index_reduce.intra`、`candidate_blocks`、`v41_topk`

### 07　KV Cache · 分库写回

[![KV Cache · 分库写回](assets/v41-ops/store.svg)](assets/v41-ops/store.svg)

本部署两个 KV 库按 FP8，索引键用 FP4 加 4 个分组尺度。只有源层写共享库。

静态累计 · Prefill **0.112493 ms**　｜　Decode **0.000143 ms**

对应字段 `cache_store`

### 08　Prefill · 双路稀疏注意力

[![Prefill · 双路稀疏注意力](assets/v41-ops/prefill.svg)](assets/v41-ops/prefill.svg)

P 为所有请求的滑窗与压缩位置对之和。两路在同一 Softmax 中归一化。投机验证也可调用此路径。

静态累计 · Prefill **23.886426 ms**　｜　Decode **0.000000 ms**

对应字段 `v41_prefill`

### 09　Decode · 共享 KV 检索

[![Decode · 共享 KV 检索](assets/v41-ops/decode.svg)](assets/v41-ops/decode.svg)

第 0、1 层没有压缩分支。其余层对长上下文最多访问 640 行，合并另计。

静态累计 · Prefill **0.000000 ms**　｜　Decode **0.115516 ms**

对应字段 `v41_decode`

### 10　Split-KV · 在线归一化合并

[![Split-KV · 在线归一化合并](assets/v41-ops/split.svg)](assets/v41-ops/split.svg)

S 受 KV 分块数限制，上限 4。单分片时直接输出，不再执行旧 MLA 的 expand_v。

静态累计 · Prefill **0.000000 ms**　｜　Decode **0.036238 ms**

对应字段 `split_kv_reduce`

### 11　Attention · 分组低秩输出

[![Attention · 分组低秩输出](assets/v41-ops/out.svg)](assets/v41-ops/out.svg)

共 8 组，每卡 2 组。每组 8 个头，组内独立投影至 1024，拼接后执行行并行投影。

静态累计 · Prefill **9.622701 ms**　｜　Decode **0.691832 ms**

对应字段 `out_group`、`out`

### 12　Attention · TP4 All-Reduce

[![Attention · TP4 All-Reduce](assets/v41-ops/attn-ar.svg)](assets/v41-ops/attn-ar.svg)

通信等待输出投影。最后一格是下游消费者，归一化时间另计。

静态累计 · Prefill **78.643200 ms**　｜　Decode **0.096000 ms**

对应字段 `attention_reduce.intra`

### 13　Router · 专家打分

[![Router · 专家打分](assets/v41-ops/router.svg)](assets/v41-ops/router.svg)

路由打分和共享专家可独立开始。账本分别记录两者，未假设完全重叠。

静态累计 · Prefill **2.307937 ms**　｜　Decode **0.197132 ms**

对应字段 `router`

### 14　Router · Top-6 专家选择

[![Router · Top-6 专家选择](assets/v41-ops/topk.svg)](assets/v41-ops/topk.svg)

默认 route_topk 按访存计。此处选专家，DSA Top-K 选历史位置。

静态累计 · Prefill **0.164969 ms**　｜　Decode **0.000201 ms**

对应字段 `route_topk`

### 15　Dispatch · 分发与重排

[![Dispatch · 分发与重排](assets/v41-ops/dispatch.svg)](assets/v41-ops/dispatch.svg)

EP=1 时跨卡分发为零，每行仍需读写 BF16 向量和处理 4 字节偏移。

静态累计 · Prefill **25.218023 ms**　｜　Decode **0.030784 ms**

对应字段 `dispatch`、`expert_permute`

### 16　Grouped MoE · 路由专家

[![Grouped MoE · 路由专家](assets/v41-ops/expert.svg)](assets/v41-ops/expert.svg)

Gate 和 Up 合成一次分组矩阵乘。按活跃专家读取 NVFP4 权重，每个专家的尾块独立填充。

静态累计 · Prefill **81.588088 ms**　｜　Decode **7.520160 ms**

对应字段 `expert_gate_up`、`expert_silu_mul`、`expert_down`

### 17　Combine · 还原与加权

[![Combine · 还原与加权](assets/v41-ops/combine.svg)](assets/v41-ops/combine.svg)

EP=1 无跨卡回传。每个元素做 6 次乘法和 5 次加法，加权读写为 2T(7H + 6) 字节。

静态累计 · Prefill **39.928126 ms**　｜　Decode **0.048740 ms**

对应字段 `expert_unpermute`、`combine`、`weighted_sum`

### 18　共享专家 · SwiGLU 与汇合

[![共享专家 · SwiGLU 与汇合](assets/v41-ops/shared.svg)](assets/v41-ops/shared.svg)

路由结果为外部输入，耗时另计。共享专家处理 T 行，不复制成 6T 行。

静态累计 · Prefill **12.145608 ms**　｜　Decode **0.282669 ms**

对应字段 `gate_up`、`silu_mul`、`down`、`shared_add`

### 19　FFN · TP4 All-Reduce

[![FFN · TP4 All-Reduce](assets/v41-ops/ffn-ar.svg)](assets/v41-ops/ffn-ar.svg)

与注意力归约分属两个同步点。T=8192 时每次每卡传输 125829120 字节，理论耗时 1.96608 ms。

静态累计 · Prefill **78.643200 ms**　｜　Decode **0.096000 ms**

对应字段 `ffn_reduce.intra`

### 20　Engram · CPU 查表与预取

[![Engram · CPU 查表与预取](assets/v41-ops/dma.svg)](assets/v41-ops/dma.svg)

仅在层 1 和 14 入口计费。80% 重叠为理论假设，CPU 查表延迟未单独计算。

静态累计 · Prefill **0.324403 ms**　｜　Decode **0.000396 ms**

对应字段 `engram_prefetch`

### 21　Engram · 批量投影与门控

[![Engram · 批量投影与门控](assets/v41-ops/engram.svg)](assets/v41-ops/engram.svg)

每个启用层每次批量调用读取一次投影矩阵，查表、激活和门控工作量随 T 增长。

静态累计 · Prefill **3.942690 ms**　｜　Decode **0.224141 ms**

对应字段 `engram`、`engram_gate`

### 22　Final RMSNorm · 输出归一化

[![Final RMSNorm · 输出归一化](assets/v41-ops/final.svg)](assets/v41-ops/final.svg)

这是独立 RMSNorm 的理论式。当前示例没有 final_norm 单列，不能直接再加一次。

### 23　LM Head · 词表投影

[![LM Head · 词表投影](assets/v41-ops/head.svg)](assets/v41-ops/head.svg)

M 只计需要 logits 的行。本例关闭 gather。输入 Embedding 复制与输出词表分片可同时成立。

静态累计 · Prefill **0.103706 ms**　｜　Decode **0.104128 ms**

对应字段 `lm_head`

### 24　Sampling · 生成输出

[![Sampling · 生成输出](assets/v41-ops/sampling.svg)](assets/v41-ops/sampling.svg)

此图表示逻辑输出。首 Token 可由最后一段 Prefill 产生，不固定追加一轮 Decode。

### 25　激活量化 · FP8 与 NVFP4

[![激活量化 · FP8 与 NVFP4](assets/v41-ops/quant.svg)](assets/v41-ops/quant.svg)

融合时转换量 A 进入 GEMM 的标量资源项。独立模式另计 R转换，读 2MK 字节，写打包数据及尺度。

### 26　权重反量化 · 非原生路径

[![权重反量化 · 非原生路径](assets/v41-ops/dequant.svg)](assets/v41-ops/dequant.svg)

上式按一份权重。原生 NVFP4 块缩放无需先写回完整 BF16 矩阵，本例不另加展开时间。

### 27　DSpark · 投机验证

[![DSpark · 投机验证](assets/v41-ops/dspark.svg)](assets/v41-ops/dspark.svg)

按单路径草拟加纠正或奖励 Token 示意。未接受项不进输出计数，实际每轮耗时取调度事件。

<!-- /operator-cards -->

## 全模型汇总

## 1. 统一符号和 Roofline 计价

令一个小算子的工作量为

```text
Work = (F, B_hbm, B_link, S, A)
```

其中 `F` 是 FLOPs，`B_hbm` 是 HBM 字节数，`B_link` 是链路字节数，`S` 是标量或特殊函数工作量，`A` 是辅助操作量。

IFSim 的基础时间为

```text
t_tensor = F / (P_tensor × η_tensor)
t_hbm    = B_hbm / (BW_hbm × η_hbm)
t_link   = B_link / (BW_link × η_link)
t_scalar = (S + A) / (P_scalar × η_scalar)
t_kernel = max(t_tensor, t_hbm, t_link, t_scalar)
```

时间单位统一为秒，输出时转换为毫秒或微秒。矩阵 Kernel 还会枚举 Tile、CTA 驻留数和 Wave 数，得到填充后的 FLOPs、额外 L2/HBM 访问量和 CTA 延迟，再取可行候选中的最小值。

同一依赖链上的算子串行相加。没有依赖且资源不冲突的算子取最大值。共享 HBM、SM、DMA 或网络资源时，先经过资源仲裁，再计算可见时间。

## 2. Embedding

### 计算流程

```text
Token ID
  → 词表行查找
  → 读取 hidden 维向量
  → 写入 hidden 状态
```

DeepSeek-V4.1 当前配置中 Embedding 在 4 张卡上复制，不做 TP，因此没有 Embedding All-Reduce。

### 理论工作量

设 token 数为 `T`，hidden size 为 `H`，元素宽度为 `w`，则

```text
B_lookup = U × H × w
B_write  = T × H × w_out
B_index  = T × index_width
B_total  = B_lookup + B_write + B_index
F        = 0
```

`U` 是实际不同的词表行数。IFSim 默认按 `U=T` 计价。

```text
t_embedding = B_total / BW_hbm
```

## 3. Residual Add + RMSNorm

### 计算流程

```text
主分支状态 + 残差状态
  → 逐元素相加
  → 计算平方和
  → 乘倒数平方根
  → 归一化输出
```

设元素总数 `E=B×T×H`，宽度为 `w`，则

```text
F_add_norm ≈ c_norm × E
B_add_norm = 3E × w（简化）或 4E × w（详细且保留残差）
```

其中 `c_norm` 包含加法、平方、归约、rsqrt 和缩放的理论操作数。实际执行中 `fused_add_rmsnorm` 会减少中间张量回写，因此以融合后的 `Work` 为准。

```text
t_add_norm = max(F_add_norm / P_scalar,
                 B_add_norm / BW_hbm,
                 special_ops / P_sfu)
```

## 4. 双路注意力及分组输出

每层均执行 5120 → 1280 → 8192 的本地 Query 投影和 5120 → 512 的 KV 投影。窗内共享一个 KV 头，位置编码占用 512 维中的 64 维。第 0、1 层只看最近 128 个位置。其余层的同一次注意力还会访问第二个库。

## 5. 压缩与跨层复用

第 2–19 层每两个 token 形成一个压缩行，第 20–39 层每个 token 一行。源层 2、8、14、20 各自产生压缩 KV 和索引键。第 2、8、14、20、24、28、32、36 层产生 Top-K，其余层读取最近的共享结果。切块时从历史 h 继续，新增行数为 floor((h+q)/c) − floor(h/c)，奇数尾部不会提前产生一整行。

索引每卡 8 个头，各 128 维。按因果有效分数 N 计费，FP32 TP4 归约链路量为 6N 字节。参考实现也可在掩码前计算整矩形，本理论值对这种实现偏乐观。第 20 层候选上限为 2048 × 8 = 16384，覆盖本例全部位置。更长上下文仍按全量打分后掩码估计，未模拟实际候选命中。

## 6. 访存与计算分离

```text
w(n) = min(n,128)
k(n) = 0                              若 c=0
k(n) = min(512,floor(n/c))             若 c>0
P = Σ [w(n) + k(n)]
F = 4 × 本卡头数 × 512 × P
B_KV = 512 × [U + (1−ρ) × (本卡头数 × P − U)]
```

U 为各请求、各组内去重后的访问行数之和。连续窗口按 64 行查询的区间并集计算。压缩位置按 16 行一组，以组尾候选数 N 近似组内总体。N 大于 512 时，假定各查询独立均匀选择，g 个查询期望触及 N × [1 − (1 − 512/N)^g] 行。N 不超过 512 时按全选处理。ρ 是 L2 对重复读取的吸收比例，默认 1。另加位置 ID、查询、输出和分片缓冲流量。改变复用不改变 P。

一次注意力对两个库共同归一化。单步 Decode 按有效行数使用至多 4 个 Split-KV 分片，再合并局部统计量。分组输出的两段 GEMM 串行，随后 TP4 All-Reduce。没有旧路径的 KV-up、absorb_q 与 expand_v。

## 7. TP4 Attention Reduce 和 FFN Reduce

### 计算流程

```text
每张卡产生局部结果
  → TP4 Reduce
  → 得到完整 hidden 状态
```

对于每卡 payload `X` 和 TP rank 数 `R=4`，环形或平衡集合通信的每 rank 链路字节为

```text
B_link = factor × X × (R-1) / R
```

其中 All-Reduce 的 `factor=2`。链路耗时为

```text
t_reduce = B_link / BW_link_effective
```

本部署采用同 NUMA PCIe switch 的理论 Gen5 x16 链路 `64 GB/s`。通信时间不和本地 GEMM 直接相加，而是放入 Program DAG，并依据通信与计算是否有重叠决定可见部分。

## 8. Router 和 Top-K

### 计算流程

```text
hidden
  → Router GEMM
  → 每 token 得到专家分数
  → Top-K 选择专家
  → 形成 token-to-expert 路由表
```

Router GEMM

```text
F_router = 2 × T × H × E
B_router = w×T×H + w×H×E + w×T×E
```

其中 `E` 是专家总数。Top-K 访存和比较次数沿用 基础 Top-K 访存公式，每项分数 2 字节、索引 4 字节。路由表还需要保存 expert id、token offset 和权重，因此这些索引字节会进入 HBM 计价。

## 9. Dispatch、Grouped MoE 和 Combine

### 9.1 Dispatch

每个 token 选择 `K` 个专家。Dispatch 先按专家重排 token，再把远端 token 发送到目标 EP rank。

```text
N_routed = T × K
B_dispatch = N_routed × H × bytes_per_element
```

跨卡部分使用 EP 拓扑分解为 intra-node 和 inter-node 两部分，分别按照对应链路带宽计价。

### 9.2 Grouped GEMM 专家计算

对专家 `e` 的有效 token 行数 `r_e`，输入宽度 `H`，专家中间维度 `I`，则

```text
F_gate_up = Σ_e 2 × r_e × H × (2I)
F_down   = Σ_e 2 × r_e × I × H
```

Grouped GEMM 的 HBM 字节为

```text
B_grouped = width × [T_active×(K+N) + N_active×K×N]
```

实际模型还包括

```text
expert_permute
  → gate_up GEMM
  → SiLU × gate
  → down GEMM
  → expert_unpermute
```

专家权重为 FP4 时，权重读取按 FP4 packed bytes 计价，scale、反量化和转换流量单独加入。每个专家的行数不均衡会使关键 rank 的 `r_e` 增大，最终以最慢 rank 的计算和通信作为该阶段的关键时间。

### 9.3 Combine

Combine 是 Dispatch 的逆过程，先把专家输出发回源 rank，再按路由权重做加权求和

```text
B_combine ≈ B_dispatch
F_weighted_sum = T × (2K-1) × H
```

Dispatch、Grouped GEMM、Combine 在 MoE 流水中可以部分重叠，但同一网络引擎、HBM 通道或专家计算资源上的争用会产生可见尾部。

## 10. Engram CPU Offload 和预取

### 计算流程

```text
CPU RAM n-gram lookup
  → DMA prefetch
  → GPU staging buffer
  → Engram projection
  → 门控更新层入口的残差
```

设 Engram 层数为 `L_e`，位置数为 `P`，每个 n-gram 列宽为 `C`，head dimension 为 `D_e`，输出维度为 `O`。

```text
B_lookup = L_e × P × C × (D_e×lookup_width
                           + ceil(D_e/32)×scale_width)
F_projection = L_e × P × 2 × (C×D_e) × O
B_weight = L_e × (C×D_e) × O × 1.125
B_activation = L_e × P × (C×D_e + O) × 2
```

独立函数可按所有启用层合计。Planner 每个层入口传入 layer_id，故每次取 L_e=1。P 为混合批次的总行数。Prefill 与 Decode 都按 B_hbm=B_lookup+B_weight+B_activation 计，每次调用的权重项只读一次。门控另按 10PH×hc_mult 标量操作与 2PH(3×hc_mult+1) 字节近似。

GPU projection 使用普通 Roofline

```text
t_engram_compute = max(F_projection/P_tensor, B_hbm/BW_hbm)
t_prefetch = B_lookup / (64 GB/s)
t_prefetch_visible = (1 - overlap) × t_prefetch
```

当前 `overlap=0.80`，所以 Engram 对关键路径的可见 DMA 尾部是预取时间的 20%。预取节点已经进入 IFSim Program DAG，不再只是独立报告字段。

## 11. LM Head 和 Logits

### 计算流程

```text
最后一个 hidden
  → vocab projection
  → logits gather（若启用）
  → sampling
  → 输出 token
```

LM Head 是 GEMM

```text
F_lm = 2 × rows × H × V_local
B_lm = input + local_weight + logits_output
```

如果词表按 TP 切分，还要加入 All-Gather。当前 DeepSeek-V4.1 配置重点采用复制式 Embedding，LM Head 是否 gather 由部署配置决定。

## 12. 量化和反量化

量化路径按阶段拆分为

```text
scale / amax 计算
  → 权重或激活量化
  → packed weight 读取
  → GEMM 输入转换或反量化
```

独立基础算子 quantization 对两个阶段使用以下固定字节模型。本例的 quantized_linear 使用图 25、26 的转换规则

```text
B_compute_scale = 2 × M × K
B_scale_matrix  = 3 × M × K
```

量化开销通常与 GEMM 并行，但当转换使用独立 DMA、转换引擎或 HBM 通道时，会通过资源仲裁产生可见时间。

## 13. 单层总耗时

```text
Engram（仅 ID 1、14）→ 归一化 → Query 和窗口 KV
→ 源层压缩或复用 → 索引打分、归约与选择或复用
→ 双路注意力 → 可选分片合并 → 分组输出 → Attention 归约
→ 归一化 → 路由与共享专家 → 加权汇合 → FFN 归约
```

静态计价对每个角色的可见内核时间求和，再按该角色出现次数累计。预取只计暴露尾部。回放按逻辑层序展开各轮工作，保留请求各自的历史与输出时刻。图示分支不会自动获得免费重叠。

## 14. 整个模型推理耗时

### Prefill

输入长度为 `S`，chunk size 为 `C` 时

```text
N_chunk = ceil(S / C)
T_prefill = Σ_i critical_path(DAG_chunk_i)
```

`max_num_batched_tokens` 会限制一个调度轮次可进入的 token 数。Continuous Batching 下，每个 chunk 还要经过 admission、排队、持续补位和资源仲裁。

### Decode

每个 decode step 只处理当前 token 和已有 KV Cache

```text
T_decode_step = critical_path(
    decode attention,
    KV cache append,
    MoE / dense FFN,
    TP communication,
    Engram if active,
    CUDA Graph overhead
)
```

DSpark 采用逐请求接受路径。若第 `j` 个请求在一次 draft 中接受 `a_j` 个 token，则有效输出 token 数是接受路径的随机变量，不能简单用 `k=3` 直接乘以 3。

### TTFT

对请求 `r`

```text
TTFT_r = t(first_output_token_r) - t(arrival_r)
```

理论分解为

```text
TTFT = queue_wait
     + chunk_admission
     + T_prefill_visible
     + 首个有效输出前尚未计入的处理时间
```

Continuous Batching Replay 直接从事件时间线中读取首 token 事件，因此会包含排队、补位、DMA 争用和混合批次影响。

### TPOT

对输出 token 数为 `O_r` 的请求

```text
TPOT_r = (t(last_token_r) - t(first_token_r)) / (O_r-1)    [O_r > 1]
mean_TPOT = mean_r(TPOT_r)
```

输出 1 个 token 时 TPOT 不适用。采用投机解码时分母为实际提交的输出数减一。被拒绝的 draft token 会计入验证工作量，却不会计入有效输出 token。

### 吞吐

在时间窗口 `W` 内

```text
input_throughput  = Σ input_tokens / W
output_throughput = Σ accepted_output_tokens / W
```

`W` 取请求级事件 Replay 的 makespan 或规定的稳态窗口，不能把静态 Kernel Ledger 的累计毫秒数直接当作窗口。

## 15. Planner 的最终合成顺序

```text
模型配置
  → 每层展开 Kernel DAG
  → 选择 Tile / Wave / 访存路径
  → 计价 HBM、L2、SM、DMA 和网络资源
  → 做同层与跨层资源仲裁
  → 检查显存容量和临时峰值
  → 生成 Prefill / Decode 事件
  → Continuous Batching Replay
  → 计算 TTFT、TPOT、吞吐和成本
  → 按 SLO 筛选并搜索最大可行并发
```

这套流程保证精细算子模型会真正影响端到端结果。若某个算子只存在于独立 ledger，而没有进入 DAG，它只能作为参考统计，不能改变 TTFT、TPOT 或吞吐。当前 Engram 预取、Embedding 复制、TP4 通信和 Continuous Batching 已接入端到端路径。
