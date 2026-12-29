# 量化、反量化与混合精度

IFSim 1.3 用同一套线性层模型估算 Prefill、Decode、显存、部署搜索和敏感性分析。它读取模型形状，不加载权重，不执行实际量化，也不预测精度损失。下文的操作数是公开的建模假设，可用实测转换吞吐替换默认值。

## 先复现单卡 B200

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1024 --quant nvfp4 --exact-decode
ifsim analyze examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1024 --quant int4 --group-size 128 --quant-override lm_head=bf16
ifsim search examples/models/qwen3.8-27b --device b200 --cards 4 --batches 1 4 8 --quant fp8 --kv-dtype fp8 --kv-group-size 128
```

下表由当前 Planner 生成。Batch=1，权重包含 LM Head，KV 与层间张量 BF16。首个 Token 来自 Prefill，后续 1023 步的平均间隔为 TPOT。表中常驻权重不含 KV、临时张量或预留空间。

<!-- precision-table -->

在这个负载下，融合 INT4 每步读取的权重和缩放共 13.211 GB，NVFP4 约 14.412 GB。后者的原生 FP4 矩阵峰值更高，长输入的 TTFT 更低。单步 Decode 主要受带宽限制，两者相差约 0.156 ms。实测若 INT4 比 NVFP4 多花超过这段时间做转换等工作，排序就可能反转。详见[单请求逐步分析](hybrid.md)。

## 选择执行路径

| --quant 预设 | 权重 / 矩阵输入 | 默认权重缩放 | 矩阵峰值 |
| --- | --- | --- | --- |
| bf16、fp16 | 16 / 16 bit | 无 | BF16 |
| int8 或 w8a16 | INT8 / BF16 | 每输出通道 | BF16 |
| int4 或 w4a16 | INT4 / BF16 | K 方向每 128 个元素 | BF16 |
| fp8_w8a16 | FP8 / BF16 | 每输出通道 | BF16 |
| nvfp4_w4a16 | NVFP4 / BF16 | 固定双层缩放 | BF16 |
| fp8 或 w8a8 | FP8 / FP8 | 每输出通道 | FP8 |
| nvfp4 或 w4a4 | NVFP4 / NVFP4 | 固定双层缩放 | FP4 |
| int8_w8a8 | INT8 / INT8 | 每输出通道 | INT8 |
| int4_w4a4 | INT4 / INT4 | K 方向每 128 个元素 | INT4 |

各层边界保留 16 位输入和输出。W4A16 和 W8A16 反量化权重后执行 16 位乘法。W4A4 和 W8A8 动态量化激活，在低精度矩阵乘法后恢复输出尺度。INT4 和 NVFP4 的原生峰值不可互换。

- B200 采用 [AISim 固定配置](https://github.com/ai-dynamo/aisim/blob/949b38b8/python/aisim/src/aisim_core/systems/b200_sxm.yaml) 的 7700 GB/s、BF16 2250、FP8 4500、FP4 9000、INT8 4500 和标量 75，计算峰值以每秒万亿次操作计。
- 自定义设备可设置 fp8、fp4、int8、int4。未声明相应原生峰值时会报错。内置原生 INT8 目前只对 B200 配置，原生 INT4 需自行提供设备参数。使用 W4A16 不要求原生 INT4 算力。
- 兼容入口 `--dtype nvfp4` 等效于 `--quant nvfp4`。旧的 `--dtype int4`、`int8` 和 `fp8` 保留 1.2 的单一宽度近似。要计入缩放和转换，请改用 `--quant`。不要叠加两套低精度参数。

## 权重字节如何计算

对于本卡矩阵 X[M,K] × W[K,N]，先按 TP 分片，再计算局部形状。常规 8 bit 数据占 KN 字节，INT4 占 N × ceil(K/2) 字节，每个输出通道独立补齐。权重缩放默认每个 2 字节，可用 `--scale-bytes 1|2|4` 设置。对 INT4 和 INT8 可设 `--zero-point`，每份缩放另配一个字节的零点。

| --scale-layout | 缩放数量 | 参数 |
| --- | ---: | --- |
| tensor | 1 | 整个本地矩阵 |
| channel | N | 每输出通道 |
| group | N × ceil(K/G) | --group-size G |
| block | ceil(K/G) × ceil(N/B) | --group-size G --block-size B |

G、B 默认都是 128。普通分组尾部只增加缩放数量，不把整个尾组的数据补齐。NVFP4 采用[双层缩放](https://developer.nvidia.com/blog/ai-model-co-design-hardware-friendly-llm-design/)，每 16 个值共享一个 FP8 E4M3 因子，每矩阵再加一个 FP32 因子。模型假设尾组补满 16 个值。其格式固定，不使用普通布局选项。

以一层 GateUp 为例，K=5120，N=34816。INT4 权重占 89,128,960 字节，每组 128 个元素，缩放占 2,785,280 字节。NVFP4 同样的数据配 11,141,120 字节的块缩放和 4 字节的全局缩放。激活输入输出流量另算。

## 量化、反量化及访存边界

设 A 为活跃矩阵份数，W 为一份权重含缩放和零点的字节数，Xq 为一份压缩输入的总字节数。W8A8 的激活按 M 行动态缩放，每行一个因子。INT4 原生激活按行打包。NVFP4 激活每行按 16 元素分组，全张量再加 4 字节。

| --quant-mode | 算子组织 | 总逻辑流量 |
| --- | --- | --- |
| bandwidth | 仅省略转换开销，保留矩阵计算 | AW + 2M(K+N) |
| fused（默认） | 转换在片上完成，不写回中间量 | AW + 2M(K+N) |
| separate，权重反量化 | 展开全部活跃权重，写 BF16，再由 GEMM 读入 | AW + 2M(K+N) + 4AKN |
| separate，激活量化 | 读 BF16，写压缩激活，GEMM 再读 | AW + 2M(K+N) + 2Xq |

独立反量化按每次调用都重新展开建模。若部署在加载时永久展开，则应按展开后的常驻权重估算。独立激活量化只落地低精度输入，乘法后的缩放仍在输出阶段执行。

### 转换操作数

IFSim 把转换记成标量等价操作 U，和矩阵 FLOPs 分开。默认以设备标量峰值作为乐观近似，可用 `--conversion-tops` 或 Device.conversion 替换。下列单位开销是模型假设，不表示不同指令具备相同的真实吞吐。

- 动态量化输入 E=MK 个值。取绝对值 E 次、分组比较 E−组数次、计算缩放组数次、乘法 E 次、转换 E 次，共 4E。4 位打包另计 M × ceil(K/2) 次，NVFP4 再加两倍块数估算二级缩放。
- 反量化一份权重 E=KN。转换和乘缩放各 E 次。4 位拆包另计 E 次，有零点再加 E 次减法。NVFP4 转 BF16 时再按每块一次合并缩放。
- 原生低精度累加后，设沿 K 的普通分段数为 J，每输出估算 J 次缩放和 J−1 次相加。有零点时每段另计一次校正。NVFP4 原生块内缩放归入矩阵峰值，输出只计一次恢复尺度。
- 权重按每份活跃矩阵转换一次。没有模拟 CTA 重复解包、寄存器压力、精度误差、字节对齐之外的后端重排和内核启动。可扫描转换速率测试结论的敏感性。

```text
单个融合核耗时 = max(2MKN / 矩阵峰值, U / 转换峰值, 字节数 / HBM 带宽)
独立执行耗时 = 转换核耗时 + 矩阵核耗时
```

独立核分别做 Roofline。标量核内普通算术与转换按串行累加。报告中的 auxiliary_ms 为转换资源时间之和，融合时已参与取最大值，不能再加到 TPOT 上。

## 混合精度、分布式与 KV

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --quant int4 --quant-override lm_head=bf16 --quant-override 0.gate_up=fp8 --tp 4
ifsim predict examples/models/qwen3.8-27b --device b200 --quant int4 --scale-layout block --group-size 64 --block-size 32 --zero-point --quant-mode separate
ifsim analyze examples/models/qwen3.8-27b --device b200 --quant nvfp4 --kv-dtype fp8 --kv-group-size 128 --conversion-tops 40
```

覆盖顺序为零起始层号加算子名、全局算子名、默认配置。命令行覆盖取完整预设，不继承全局布局。可用 analyze 的 prefill_ms 查找名称，只有线性投影能覆盖。MLA 的 kv_up 同时控制 Decode 的 absorb_q 和 expand_v。MoE 的同名专家投影共享策略。

Embedding、卷积、Norm 和 GDN 状态保持原精度。若词表共享但输出头量化，假设同时保留 16 位输入表与压缩输出表。MoE 常驻容量按全部本地专家，访存按活跃专家。每个 PP 段额外预留该段最大的独立转换缓冲。MLA 两阶段共享投影时按各存储分项的较大值预留，忽略阶段切换重排。

KV 设置独立于线性层。仅设 `--kv-dtype fp8` 或 `int8` 时保持旧的 1 字节近似。另加 `--kv-group-size G` 后，每个 Token 的 K、V 每头各附加 2 × ceil(dim/G) 字节缩放，写入按每值 4 次转换操作、历史读取按 2 次估算，均融合计算。MLA 的潜在向量与 DSA 索引分别分组。Qwen 示例单卡每位置 KV 从 BF16 的 65536 字节降到 8 位分组 128 的 33280 字节，固定 GDN 状态不变。

## Python 复算与报告

```python
from ifsim import DEVICES, Model, Quantization, analyze, quantized_linear, sensitivity, Plan

m = Model.from_hf("examples/models/qwen3.8-27b")
q = Quantization("int4", layout="group", group_size=128, mode="separate")
cost = quantized_linear(1, 5120, 34816, q)
print(cost.payload, cost.scales, cost.scratch)
print(cost.conversion.on(DEVICES["b200"].hardware()).us)

r = analyze(m, device=DEVICES["b200"], prompt=8192, output=1024, quant=q,
            quant_overrides={"lm_head": "bf16", "0.gate_up": "fp8"})
print(r["prediction"]["stage_storage"])
print(r["prediction"]["decode_work"]["matrix_scales_bytes"])
print(sensitivity(m, Plan(), "quant", ["int4", "fp8", "nvfp4"], device=DEVICES["b200"]))
```

- 单独估算可用 `quantize(M, K, "nvfp4")` 或 `dequantize(K, N, "int4")`。两者返回 Work，special 是拆包、转换等明细，不应重复计入 auxiliary_ops。
- stage_storage 的 payload、scales、zeros 共同构成该段常驻权重，scratch 已包含在 activation。matrix_bytes 是活跃线性权重读量，随专家覆盖变化。kv_scale_bytes 包括实际读写的缩放。activation_scale_bytes 表示逻辑激活缩放大小，融合时不计 HBM。
- critical_projection_rows 对应第一个普通注意力投影本身，独立转换核不计入该临界值。kv_crossover_history 比较历史 KV 读取与压缩权重读取，不含解包工作区的往返。
