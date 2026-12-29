# IFSim 推理性能分析

用 Python 估算大模型推理中每个算子的计算量、显存流量和通信时间。只需模型形状和硬件规格，无需 GPU 或实测数据库。

[生成理论报告](analysis.md){ .md-button .md-button--primary } [搜索部署方案](search.md){ .md-button }

用[端到端精细计价](integrated.md)从逐核耗时追溯首 Token 延迟、逐请求 TPOT 和吞吐搜索结果。也可以[调整 B200 示例的时延上限](b200-slo.md)，直接查看每档并发能否达标。

从 [统一公式](unified.md) 了解单个算子、单卡模型、单机多卡和多机多卡如何使用同一套时间模型。

## 安装

Python 3.10 及以上，运行时仅使用标准库。

```bash
git clone https://github.com/taishan1994/IFSim.git
cd IFSim
python -m pip install -e .
```

## 从模型开始

```bash
python -m ifsim predict examples/models/qwen3-8b --tp 2 --batch 4
python -m ifsim search examples/models/deepseek-v32 --cards 8 --dtype int4 --batches 1 4
```

第一条命令预测指定方案，第二条在 8 卡上寻找可容纳模型的方案。替换为[本地模型配置](config.md)后，可进一步查看[显存分项](memory.md)、[并行通信](parallel.md)与[延迟分解](performance.md)。

## 从算子开始

[混合模型实战](hybrid.md) 包含 GDN、Gated GQA、词表并行和分阶段显存估算。

同一组 BF16 权重分别处理 1、128 和 512 个 Token。

```python
from ifsim import H100, gemm

for m in (1, 128, 512):
    r = gemm(m, 4096, 4096).on(H100)
    print(m, round(r.us, 2), r.bottleneck)
```

| Token 数 | 理论耗时 | 主导因素 |
| ---: | ---: | --- |
| 1 | 10.02 μs | 显存带宽 |
| 128 | 10.64 μs | 显存带宽 |
| 512 | 17.37 μs | 计算吞吐 |

从 1 增至 128 时，权重只需读取一次，耗时增加约 6%。到 512 时，计算时间超过访存时间。这是单次矩阵乘法的理想估计，不能直接视为模型生成速度。

## 算子索引

| 算子 | 与 AISim 的关系 |
| --- | --- |
| [GEMM · 矩阵乘法](kernels/gemm.md) | 参考实现 |
| [BMM · 批量矩阵乘法](kernels/bmm.md) | 推广 |
| [Grouped GEMM · 专家矩阵乘法](kernels/grouped_gemm.md) | 推广 |
| [Elementwise · 逐元素操作](kernels/elementwise.md) | 参考实现 |
| [Reduction · 行求和](kernels/reduction.md) | 独立扩展 |
| [MemoryOp · 数据搬运](kernels/memory_op.md) | 参考实现 |
| [Embedding · 词向量查表](kernels/embedding.md) | 参考实现 |
| [Quantization · 量化缩放](kernels/quantization.md) | 参考实现 |
| [Attention · 预填充与解码](kernels/attention.md) | 参考实现 |
| [Top‑K · 路由筛选](kernels/topk.md) | 独立扩展 |
| [Collective · 集合通信](kernels/collective.md) | 参考实现 |
| [P2P · 点对点传输](kernels/p2p.md) | 参考实现 |
| [RMSNorm · 均方根归一化](kernels/rmsnorm.md) | 独立扩展 |
| [L2Norm · 向量归一化](kernels/l2norm.md) | 独立扩展 |
| [Fused Add RMSNorm · 残差融合](kernels/fused_add_rmsnorm.md) | 独立扩展 |
| [Gated RMSNorm · 门控归一化](kernels/gated_rmsnorm.md) | 独立扩展 |
| [Activation · 激活函数](kernels/activation.md) | 独立扩展 |
| [SiLUAndMul · FFN 门控](kernels/silu_and_mul.md) | 独立扩展 |
| [SigmoidAndMul · 输出门控](kernels/sigmoid_and_mul.md) | 独立扩展 |
| [Softmax · 稳定归一化](kernels/softmax.md) | 独立扩展 |
| [RoPE · 部分旋转](kernels/rope.md) | 独立扩展 |
| [Fused QK Norm RoPE · 归一化与旋转](kernels/fused_qk_norm_rope.md) | 独立扩展 |
| [Causal Conv1D · 因果逐通道卷积](kernels/causal_conv1d.md) | 独立扩展 |
| [GDN Gate · 写入与衰减](kernels/gdn_gate.md) | 独立扩展 |
| [Recurrent Delta Rule · 逐步递推](kernels/recurrent_gated_delta_rule.md) | 独立扩展 |
| [Chunk Delta Rule · 分块预填充](kernels/chunk_gated_delta_rule.md) | 独立扩展 |


参考实现沿用对应 SOL 公式。推广表示调整了输入或形状。独立扩展使用 IFSim 自己的假设，页面中的 AISim 链接用于对照。
