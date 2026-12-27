# Quantization · 量化缩放

m×k 为待处理矩阵。stage 指定本次计算的阶段。

## 推导

```text
compute_scale: D = 2mk
scale_matrix:  D = 3mk
```

前者按每元素 2 字节计，后者按每元素 3 字节计。若两次独立扫描串行执行，合计 5mk 字节。

访存时间为 D / hbm。 

## Python 示例

```python
from ifsim import H100, quantization

work = quantization(128, 4096, stage="scale_matrix")
result = work.on(H100)
print(result.us, result.bottleneck)
```

<!-- estimate -->

## 适用范围

本页保留 AISim 简化算子。新 API `quantize`、`dequantize` 和 `quantized_linear` 的分组、尾块、临时缓冲与转换时间推导见[量化手册](../precision.md)。

系数来自 AISim 特定缩放路径。不能直接套用到任意 FP4 打包、反量化或融合量化。

## 源码与依据

参考实现 · [AISim 相关实现](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/gemm.rs#L490) · [IFSim Python](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/kernels.py)

<!-- source -->
