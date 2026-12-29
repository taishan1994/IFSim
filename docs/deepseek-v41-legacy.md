# v2.24.48 历史结果与旧图

> 此页保留旧版通用 MLA 近似、重复计入 Engram 的账本及旧图。请勿用于当前部署决策。参见[最新搜索](deepseek-v41-pro6000.md)。

## 整体模型结构

![DeepSeek-V4.1-Flash 整体模型结构](assets/deepseek-v41-flash-model-structure.png)

上图从输入 token 展开到输出采样，并展开一个代表性 Transformer 层。主路径重复 40 层，Engram 分支只在第 1 层和第 14 层启用。图中的 Q/KV 投影、DSA 索引器和 MLA 注意力属于并行候选路径，TP4 Reduce、Grouped MoE 的 Dispatch/Combine 以及 FFN Reduce 按依赖关系汇合。Engram 采用 CPU RAM 常驻、DMA 预取到 GPU staging buffer 后再做投影。该图是结构和依赖关系的理论抽象，不代表某一次实测 kernel trace。

大算子内部流程、工作量公式、Roofline 计价、层级关键路径以及 TTFT/TPOT/吞吐合成规则见 [DeepSeek-V4.1-Flash 大算子计价与端到端耗时](deepseek-v41-cost-model.md)。

## 搜索口径

Planner 对每个并发候选生成请求集合，并执行模型级 Kernel DAG。算子时间来自已有 GEMM、Attention、MoE、量化、DSA、Engram 和 CUDA Graph 计价。通信时间通过 TP4 的 `Topology` 计算，显存峰值参与 `fits` 判断。

TTFT 场景只检查 `mean TTFT <= 2000 ms`，TPOT 场景只检查 `mean TPOT <= 30 ms`。TPOT 场景仍然报告 TTFT 和最大 ITL，便于发现混合部署中的排队影响，但它们不是本次 TPOT 约束。

## 结果

### 输入 8192、输出 1，TTFT 约束

最大有效并发为 **C=1**，对应 10 个请求。

| 指标 | 理论值 |
|---|---:|
| mean TTFT | 1242.25 ms |
| 输入吞吐 | 6594.49 token/s |
| 输出吞吐 | 0.80 token/s |
| 约束 | 满足 `TTFT <= 2 s` |

C=2 时 TTFT 已升至 2409.79 ms，因此不满足约束。该场景的输入吞吐在当前 closed-loop 定义下基本保持不变，增加并发主要增加排队等待。

### 输入 8192、输出 1024，TPOT 约束

最大有效并发为 **C=11**，对应 110 个请求。

| 指标 | 理论值 |
|---|---:|
| mean TPOT | 28.78 ms |
| 输出吞吐 | 354.52 token/s |
| 输入吞吐 | 2836.20 token/s |
| mean TTFT | 2221.90 ms |
| max ITL | 1237.50 ms |
| 约束 | 满足 `TPOT <= 30 ms` |

C=12 时 mean TPOT 为 31.24 ms，越过约束。因而 C=11 是 Continuous Batching Replay 验证的最大可行点。TPOT 场景的 TTFT 不参与本次筛选。

快速静态搜索给出的 C=10 是候选点。接入 Continuous Batching 后，C=11 仍满足 TPOT 约束，最终以 Replay 验证结果为准。

## 算子级耗时明细

![两个场景的端到端时间线、算子耗时和 TP4 通信开销](assets/pro6000-e2e-breakdown.png)

图中第一行是 Replay 请求级时间线。第二行是静态 Kernel Ledger 的累计算子时间，第三行是 64 GB/s 有效 P2P 拓扑下的 TP4 intra-node 通信计价。图中的 Prefill Ledger 是批次累计值，不能直接当作某个请求的 TTFT。

算子表来自同一部署参数下的 IFSim 静态 Kernel Ledger。Prefill 列是该批次所有 8192-token 输入的累计理论内核时间，Decode 列是 C=10 参考批次的单个 decode step 理论内核时间。Continuous Batching Replay 的 TTFT 和 TPOT 还会经过 chunk admission、排队、持续补位和 DSpark 接受路径，因此不会简单等于这些列的加和。

### TTFT 场景 C=1

| Prefill 算子 | 理论耗时 |
|---|---:|
| MLA Prefill | 860.764 ms |
| TP Attention Reduce | 78.653 ms |
| TP FFN Reduce | 78.653 ms |
| Expert Gate-Up | 47.355 ms |
| Expert Down | 29.982 ms |
| Expert Permute / Unpermute | 25.221 / 25.221 ms |
| Output projection | 15.182 ms |
| Weighted Sum | 14.712 ms |
| Add + RMSNorm | 12.608 ms |
| KV Up | 6.711 ms |
| Engram Projection / Prefetch | 10.309 / 0.649 ms |
| 其余算子合计 | 35.610 ms |
| **Kernel Ledger 合计** | **1244.731 ms** |

Continuous Batching Replay 的 mean TTFT 是 **1242.250 ms**。Engram 预取和投影已经进入 packed lane DAG。

### TPOT 场景 C=11

| 算子 | Prefill 累计 | Decode 单步 |
|---|---:|---:|
| MLA Prefill / Attention | 8607.639 ms | — |
| TP Attention Reduce | 786.528 ms | 0.096 ms |
| TP FFN Reduce | 786.528 ms | 0.096 ms |
| Expert Permute / Unpermute | 252.211 / 252.211 ms | — |
| Expert Gate-Up | 186.359 ms | 5.005 ms |
| Expert Down | 156.220 ms | 2.510 ms |
| Engram Projection / Prefetch | 103.092 / 6.489 ms | 4.434 / 0.001 ms |
| Weighted Sum | 147.119 ms | — |
| Output projection | 140.343 ms | 1.057 ms |
| Add + RMSNorm | 126.081 ms | — |
| KV Up / Shared Add | 65.332 / 63.040 ms | — |
| 其余算子合计 | 381.545 ms | 2.081 ms |
| **Kernel Ledger 合计** | **11981.494 ms** | **15.374 ms** |

Decode Kernel Ledger 的 15.374 ms 已包含 Engram Projection 和 DMA 预取尾部。Continuous Batching Replay 在 C=11 下得到 TPOT **28.782 ms**，其中包含 DSpark draft/verify、持续补位和请求级资源仲裁。

## 显存占用

| 场景 | 权重 | KV 与运行时峰值 | CUDA Graph pool | Planner 峰值 |
|---|---:|---:|---:|---:|
| TTFT C=1 | 80.41 GB | 1.35 GB | 0 | 83.91 GB |
| TPOT C=11 | 80.41 GB | 1.35 GB | 2.54 MB | 96.11 GB |

这里的 Planner 峰值是 Replay 三个 DSpark 随机种子都得到的峰值，约为 **78.49 GiB**，低于单卡 96 GB 显存。静态满批次预留会包含更多临时工作区，不能拿它替代 chunked replay 的实际峰值。

## 通信开销

4 张卡位于同一个 NUMA 节点和 PCIe switch，因此本次拓扑没有跨节点通信。通信量仍然通过 TP4 的 reduce 路径计价，使用 64 GB/s 理论 P2P 速率。

| 场景 | Embedding Reduce（无通信） | Attention Reduce | FFN Reduce | 通信计价合计 |
|---|---:|---:|---:|---:|
| TTFT C=1 | 0 ms | 78.653 ms | 78.653 ms | **157.306 ms** |
| TPOT C=11 Prefill | 0 ms | 786.528 ms | 786.528 ms | **1573.056 ms** |
| TPOT C=11 Decode | 0 ms | 0.096 ms | 0.096 ms | **0.192 ms** |

`inter`、`dispatch`、`combine` 和 `pipeline` 在这两个 TP4 单节点场景中均为零。若 4 张卡跨 NUMA 或跨 PCIe root complex，需要更换 `Topology` 参数，通信时间和可行并发会随之变化。

## TTFT 与 TPOT 分解

TTFT 的理论链路可以写成

```text
TTFT = admission + chunked prefill + TP reduce + first-token logits + queue
```

在 C=1 场景中，Continuous Batching Replay mean TTFT 为 1242.250 ms，排队时间为 0 ms。C=11 场景使用 110 个动态补位请求，Replay mean TTFT 为 2221.904 ms。

TPOT 的理论链路可以写成

```text
TPOT = decode kernel + CUDA Graph submission + DSpark draft/verify + rejection + batch arbitration
```

C=11 的静态 decode kernel 基线约为 16.618 ms，Continuous Batching Replay TPOT 为 28.835 ms。差值来自 DSpark draft、验证、接受率随机路径、持续补位和 batch 内资源争用。完整结果保存在 `pro6000-continuous-replay.json`。

完整明细保存于 `examples/models/deepseek-v41-flash-1017/pro6000-operator-breakdown.json`，包括逐算子 ledger、工作量、显存阶段、通信 ledger 和三随机种子 Replay 统计。

## Layer 级拆分与依赖图

![Layer 级耗时、Engram 层和算子依赖关系](assets/pro6000-layer-dependencies.png)

IFSim 将 40 个 Transformer Layer 按以下层次展开：

```text
Layer
├── Residual + RMSNorm
├── MLA / DSA Attention
│   ├── Q/KV projection
│   ├── DSA index query / key / score / top-k
│   ├── KV cache store / latent read
│   ├── MLA attention or decode absorb
│   └── output projection
├── TP Attention Reduce
├── MoE / FFN
│   ├── router / route top-k
│   ├── dispatch
│   ├── expert gate-up / SiLU-Mul / down
│   ├── combine / weighted sum
│   └── shared expert branch
├── TP FFN Reduce
└── Engram CPU→GPU path on layers 1 and 14
    ├── CPU RAM lookup
    ├── DMA prefetch to GPU staging buffer
    └── Engram projection
```

默认串行关键路径为 `Norm → Attention → Attention Reduce → MoE/FFN → FFN Reduce → Engram Prefetch → Engram Projection → Residual Output`。Engram 表在 CPU RAM 常驻，按 64 GB/s 理论主机链路预取到 GPU staging buffer，预取默认与上一层重叠 80%，只把未覆盖尾部计入关键路径。Attention projection、DSA index projection 和专家内部的部分矩阵计算属于同一前驱下的并行候选，最终由执行资源仲裁和 HBM/通信瓶颈决定暴露时间。

Layer 图中的每层时间是从完整 phase ledger 中扣除 Embedding、LM Head 和全局开销后，按 40 层分配的理论值。Engram 的额外时间只加入第 1、14 层。完整层级 JSON 和图片生成脚本分别是 `pro6000-layer-breakdown.json` 与 `pro6000_layer_breakdown.py`。
