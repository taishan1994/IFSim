# Qwen3.8-27B 混合模型分析

[1.4 模型级分块与混合批次](chunked.md) 在整模执行之间传递历史 KV、卷积与递归状态。本页的原始基准保留整段 Prefill。

IFSim 1.2 读取原始 [text_config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json) 的层序。示例保留文本配置，未加载权重。估算从输入 ID 到词表分数，不含视觉编码器、MTP 或采样。公式参考 [Transformers 的分块实现](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L333)。

## B200 单卡逐算子耗时

1 个请求，8192 个输入 Token，生成 1 个 Token。权重与 KV 均为 BF16，GDN 状态 FP32，分块长度 64，无共享前缀。按照 [AISim 的 B200 SXM 配置](https://github.com/ai-dynamo/aisim/blob/949b38b8/python/aisim/src/aisim_core/systems/b200_sxm.yaml)，矩阵峰值 2250 TFLOPS、标量 75 TFLOPS、HBM 7700 GB/s。保留末位做输出投影，无后续 Decode。理想前向 **204.8054 ms**，FFN 占 64.32%。总工作量 415.352 TFLOPs，逻辑 HBM 流量 323.597 GB。

每行计算与访存时间均为单次。取两者最大值再乘调用次数，最后累加。例子中 GateUp 每次计算 2×8192×5120×34816 FLOPs，约 1298.035 μs，访存约 131.276 μs，64 层共 83.0742 ms。融合的 QZKV、AddNorm 等按一个执行单元计。单卡通信耗时为零，未列。分块三角求解使用理想矩阵峰值，实际耗时可能明显更高。

[![单卡 B200 推理全流程与算子耗时](b200-flow.svg)](b200-flow.svg)

<!-- b200-report -->

```bash
ifsim analyze examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1
python examples/models/qwen3.8-27b/b200_report.py
```

第二条命令用当前源码重算并校验每个算子，将 CSV 写在脚本旁。表格不含分词、调度、内核启动、采样和数据传输等服务开销。

## B200 单请求 TPOT（8192 → 1024）

沿用上面的 BF16 参数。首个 Token 来自 Prefill，之后执行 1023 次 Decode。平均 TPOT 是这些间隔的算术平均值，不含首个 Token 的等待时间。

```bash
ifsim analyze examples/models/qwen3.8-27b --device b200 --batch 1 --prompt 8192 --output 1024 --exact-decode
python examples/models/qwen3.8-27b/b200_decode.py
```

第二条命令在示例目录生成逐步明细 b200-8192-1024-steps.csv 与按算子汇总的 b200-8192-1024-ops.csv。逐步明细只累计一次 Prefill。

| 输出 Token 序号 | 历史 KV 长度 | 16 层 Attention 核心 μs | 单步 ms |
| ---: | ---: | ---: | ---: |
| 2 | 8192 | 69.775 | 6.769909 |
| 257 | 8447 | 71.945 | 6.772079 |
| 513 | 8703 | 74.124 | 6.774258 |
| 769 | 8959 | 76.303 | 6.776437 |
| 1024 | 9214 | 78.473 | 6.778608 |

| 模块 | 平均 ms/Token | TPOT 占比 |
| --- | ---: | ---: |
| FFN | 4.446779 | 65.64% |
| GDN | 1.486325 | 21.94% |
| Gated GQA | 0.510168 | 7.53% |
| LM Head | 0.330299 | 4.88% |
| 输入查表及主干归一化 | 0.000686 | 0.01% |

这组条件下，IFSim 对每个算子取计算与访存时间的较大值，全部取到访存侧。每步固定流量 51,591,429,124 字节，其中线性权重 51,243,909,120 字节。每增加一个历史位置，16 层 GQA 合计多读 65,536 字节，GDN 仅更新定长状态。可用下面的公式独立核对单步耗时。

```text
历史长度 L = 8192 + Decode 步号 − 1
单步 ms = (51,591,429,124 + 65,536 × L) / 7,700,000,000
平均 L = (8192 + 9214) / 2 = 8703
平均 TPOT = 6.774258 ms
总耗时 = 204.805355 + 1023 × 6.774258 ≈ 7134.87 ms
```

纯 Decode 约 147.62 Token/s，含首 Token 等待约 143.52 Token/s。小批量下实际带宽利用率、算子启动与采样都会影响结果，表中为理想前向估算。

## B200 权重精度与 TPOT

单请求输入 8192、输出 1024，统计 1023 个 Decode 间隔。使用 [Planner 量化预设](precision.md)，默认包含 LM Head。Embedding、层间激活与 KV 为 BF16，递归状态 FP32。每个线性层按一次读取权重及缩放参数计算，本例的融合转换资源时间均被访存时间覆盖。下表是带宽下界，未测量精度损失与内核效率。

| 权重格式 | 线性权重含缩放 GB/步 | 平均 TPOT ms | Decode Token/s | 相对 BF16 | 保留 BF16 输出头 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 51.244 | 6.7743 | 147.62 | 1.00× | 6.7743 |
| FP8 | 25.630 | 3.4478 | 290.04 | 1.96× | 3.6129 |
| INT8 | 25.630 | 3.4478 | 290.04 | 1.96× | 3.6129 |
| INT4 | 13.211 | 1.8350 | 544.97 | 3.69× | 2.0801 |
| NVFP4 | 14.412 | 1.9909 | 502.28 | 3.40× | 2.2283 |

对每个 K×N 矩阵，按以下方式计算字节数。FP8 和 INT8 采用相同的逐输出通道 2 字节缩放假设；INT4 为对称分组，无零点。NVFP4 使用 [NVIDIA 双层缩放格式](https://developer.nvidia.com/blog/ai-model-co-design-hardware-friendly-llm-design/)，每 16 个值共享一个 E4M3 因子，每个模拟矩阵另有一个 FP32 因子。

```text
BF16       2KN
FP8/INT8   KN + 2N
INT4       KN/2 + 2KN/128
NVFP4      KN/2 + KN/16 + 4
平均 TPOT (ms) = (各矩阵总字节 + 917879812) / 7700000000
```

平均其他流量 917,879,812 字节来自逐步计算，包含历史 KV、状态及激活。INT4 与 NVFP4 的权重数据同为 12.811 GB，缩放分别约 0.400 GB 和 1.601 GB。若 INT4 每步多出的解包等开销比 NVFP4 高出 0.156 ms 以上，其理论优势就会消失。

运行 `python examples/models/qwen3.8-27b/b200_precision.py` 生成 b200-8192-1024-precision.csv。1.3 脚本直接调用通用 Planner 的 exact_decode，逐项核对 1023 步。可用 `--quant` 复现，独立反量化和 Prefill 对比见[量化手册](precision.md)。

## 运行一次分析

```bash
ifsim analyze examples/models/qwen3.8-27b --prompt 8192 --output 128
ifsim predict examples/models/qwen3.8-27b --prompt 8192 --output 128 --tp 4
ifsim search examples/models/qwen3.8-27b --cards 8 --per-node 4 --node-gbs 100 --gpu-gbs 50 --batches 1 4 8
```

前两条使用 H100、BF16、单请求、每卡预留 2 GiB。第三条是假设的两机八卡，带宽单位 GB/s，搜索同时考虑 TP、PP、DP。EP 固定为 1。

| 方案 | 单卡峰值 GiB | TTFT ms | TPOT ms |
| --- | ---: | ---: | ---: |
| 单卡 | 53.72 | 466.45 | 15.562 |
| TP4 | 15.05 | 164.18 | 3.897 |

表中为静态串行执行估算，未校准硬件。查看 JSON 的 prefill_work 与 decode_work 可按算子核对 FLOPs、HBM、状态与特殊函数。每个内核分别做 Roofline，再按依赖累加。特殊函数次数未折算耗时。

## 如何从单层组成整模

| 模块 | 单层或单表参数 | 份数 | 计算路径 |
| --- | ---: | ---: | --- |
| 输入表 | 1,271,398,400 | 1 | 按 ID 读取，按词表分片归约 |
| GDN | 115,876,064 | 48 | 四个输入投影、卷积、门控、Delta Rule、输出门与投影 |
| Gated GQA | 104,858,112 | 16 | QZKV、归一化和旋转、注意力、门控、输出投影 |
| FFN | 267,386,880 | 64 | GateUp、SiLUAndMul、Down |
| RMSNorm | 5,120 | 129 | 首次独立执行，其余与残差合并 |
| 输出表 | 1,271,398,400 | 1 | 只投影保留的位置 |

合计 26,895,998,464 个参数。组合模块返回一组 Op，可独立检查本卡权重元素数与计算量。

```python
from ifsim import Model, Plan, gdn, gated_gqa, analyze

m = Model.from_hf("examples/models/qwen3.8-27b")
p = Plan(tp=4, pp=2, batch=2)
for block in (gdn, gated_gqa):
    for op in block(m, p, 8193, decode=True):
        print(op.name, op.weights, op.work.flops, op.work.hbm_bytes)
report = analyze(m, p, prompt=8192, output=128)
print(report["prediction"]["stages"])
```

### GDN

单卡输入先投影出 QKV 共 10240 维、Z 共 6144 维和两路 48 维门控。经过[卷积](kernels/causal_conv1d.md)、[门控](kernels/gdn_gate.md)和 [QK 归一化](kernels/l2norm.md)，Prefill 进入[分块求解](kernels/chunk_gated_delta_rule.md)，Decode 进入[递推](kernels/recurrent_gated_delta_rule.md)。两条路径都用[门控归一化](kernels/gated_rmsnorm.md)与输出投影回到 5120 维。

单层单请求的固定状态为 48×128×128×4 + 10240×4×2 字节，48 层共 147.75 MiB。TP 必须均分 16 个键头和 48 个值头。分块大小由 --chunk 指定，默认 64，尾块计算补齐。工作区按两份 FP32 块矩阵和变换后的 K/V 估算，每层复用。HBM 流量按融合边界计，不含全部临时张量的反复读写。

### Gated GQA

每层 Q 和门值各 6144 维，K/V 各 1024 维。合并投影宽度为 14336。Q 和 K 的 28 个头各归一化 256 维，其中 64 维参与[旋转](kernels/fused_qk_norm_rope.md)。[因果注意力](kernels/attention.md)后用 [SigmoidAndMul](kernels/sigmoid_and_mul.md) 门控，再经输出投影和 TP AllReduce。KV 头不足时按既有规则复制。

单卡每个历史位置增加 16×2×4×256×2 = 65536 字节。8192 个已缓存位置加固定状态共 659.75 MiB。规划器另为后续输出预留缓存。--prefix 只共享完整 KV 页，不减少 Prefill 算术量，不共享 GDN 状态。PP 按实际层序逐段计数。报告的 gdn_state_bytes 和 kv_bytes_per_position 跨 PP 各段求和，已考虑本地批量和 TP，每卡请查看 stages。

### FFN 与残差

[FFN](swiglu.md) 默认融合 [SiLU 与乘法](kernels/silu_and_mul.md)。--unfused-swiglu 可比较额外读写。首层前做 [RMSNorm](kernels/rmsnorm.md)，每个混合模块和 FFN 后做一次 [Add RMSNorm](kernels/fused_add_rmsnorm.md)，末次包含最终归一化。旧架构默认保持 1.1 简化口径，可用 --detailed 启用主干归一化、查表写回和门控计数。

### 输入表和 LM Head

vocab_parallel_embedding 采用词表分片，按最忙卡估计读取全部请求的命中行，详细模式每位置读 4 字节 ID 并写 BF16 输出，随后归约完整隐藏向量。lm_head 每卡保存向上取整的 V/TP 行，若保留 J 个位置，单卡计算量为 2JH ceil(V/TP)。默认每请求只保留末位，--logits-to-keep 0 表示全部，Decode 始终每请求一行。--gather-logits 可启用完整分数 AllGather，否则结果保持分片。选行视为视图，未计复制。

```python
from ifsim import lm_head, vocab_parallel_embedding

for op in vocab_parallel_embedding(8192, 5120, 248320, tp=4):
    print(op.name, op.work)
for op in lm_head(1, 5120, 248320, tp=4, gather=True):
    print(op.name, op.work)
```

单请求 Decode 的线性权重按每批读取一次计，含 LM Head 共 51,243,909,120 字节。与 BF16 历史 KV 读取相等时，批量乘历史长度为 781,920。该交点比较两类流量，不预测延迟拐点。使用 `--quant` 后交点按实际打包与缩放字节重新计算。
