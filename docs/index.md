# IFSim 推理性能分析

用 Python 估算大模型推理中每个算子的计算量、显存流量和通信时间。只需模型形状和硬件规格，无需 GPU 或实测数据库。

[生成理论报告](analysis.md){ .md-button .md-button--primary } [搜索部署方案](search.md){ .md-button }

**1.1 新增** · [多层 Roofline 与性能拐点](resources.md) · [跨机拓扑与扩展效率](distributed.md) · [专家覆盖、KV 分页和生成优化](scenarios.md)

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
python -m ifsim predict examples/qwen3-8b --tp 2 --batch 4
python -m ifsim search examples/deepseek-v32 --cards 8 --dtype int4 --batches 1 4
```

第一条命令预测指定方案，第二条在 8 卡上寻找可容纳模型的方案。替换为[本地模型配置](config.md)后，可进一步查看[显存分项](memory.md)、[并行通信](parallel.md)与[延迟分解](performance.md)。

## 从算子开始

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


参考实现沿用对应 SOL 公式。推广表示调整了输入或形状。独立扩展使用 IFSim 自己的假设，页面中的 AISim 链接用于对照。
