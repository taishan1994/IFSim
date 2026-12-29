# 模型、硬件与精度

## 从本地配置创建模型

```python
from ifsim import Model, Plan, Device, predict
model = Model.from_hf("examples/models/qwen3-8b")
gpu = Device(gib=80, bf16=989, bandwidth=3350, link=450, scalar=67, fp8=1978)
r = predict(model, Plan(tp=2, batch=4), device=gpu, dtype="fp8", kv_dtype="bf16")
print(r.fits, r.peak.total / 2**30)
```

支持目录、config.json 文件路径、Python 字典，以及嵌套的 text_config。解析只读取形状，既不下载权重也不执行远程代码。示例摘取自 [Qwen3‑8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 和 [DeepSeek‑V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json)。

| HF 字段 | 对计算的影响 |
| --- | --- |
| hidden_size、num_hidden_layers、intermediate_size、vocab_size | 残差宽度、层数、稠密 FFN 和词表 |
| num_attention_heads、num_key_value_heads、head_dim | 本地 Q/K/V 形状。缺省头维取 hidden_size / 头数 |
| max_position_embeddings、sliding_window | 请求上限与窗口截断 |
| tie_word_embeddings | 同一阶段的输入输出权重共享 |
| n_routed_experts 或 num_local_experts、num_experts_per_tok | 常驻专家数与激活专家数 |
| first_k_dense_replace、moe_layer_freq、n_shared_experts | 稠密前缀、专家层间隔和共享专家 |
| kv_lora_rank、q_lora_rank、qk_nope_head_dim、qk_rope_head_dim、v_head_dim | [MLA](mla.md) 压缩与投影维度 |
| index_n_heads、index_head_dim、index_topk | [DSA](dsa.md) 索引与选取规模 |

覆盖 Llama、Mistral、Qwen2/3 稠密版、Mixtral 和 DeepSeek V2/V3/V3.2 的常见 SiLU 解码器形状。缺失 model_type 时按通用形状处理。1.2 支持 [qwen3_5_text 稠密混合主干](hybrid.md)，要求 GDN 与门控全注意力混排、FP32 递归状态。不含视觉编码器、MTP 和自定义层。

## 硬件库

| --device | GiB | BF16 TFLOPS | FP8 TFLOPS | HBM GB/s | 单向互联 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| a100 | 80 | 312 | 不支持 | 2039 | 300 |
| h100（默认） | 80 | 989 | 1978 | 3350 | 450 |
| h200 | 141 | 989 | 1978 | 4800 | 450 |

SXM 参数参考 [AISim systems](https://github.com/ai-dynamo/aisim/tree/949b38b8/python/aisim/src/aisim_core/systems)。自定义卡用以下格式保存为 gpu.json，传入 `--device gpu.json`。scalar 是 FP32 标量峰值，单位 TFLOPS。fp8 可省略。

```json
{"gib":80,"bf16":989,"bandwidth":3350,"link":450,"scalar":67,"fp8":1978}
```

## AISim 设备与拓扑

[硬件表来源](https://github.com/ai-dynamo/aisim/tree/949b38b8/python/aisim/src/aisim_core/systems)固定在 949b38b8。容量从字节除以 2³⁰，计算和带宽按十进制。仅提取硬件字段，不应用经验带宽折扣、固定延迟和额外内存常量。短名 a100、h100、h200、b200、b300 对应同名 SXM。

| 设备名称 | BF16 TFLOPS | HBM GB/s | 单向卡间 GB/s | 每节点卡数 | 单卡跨节点 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| a100_pcie | 312 | 1935 | 32 | 8 | 25 |
| a100_sxm | 312 | 2039 | 300 | 8 | 25 |
| a30 | 165 | 933 | 32 | 8 | 25 |
| b200_sxm | 2250 | 7700 | 900 | 8 | 50 |
| b300_sxm | 2250 | 7750 | 900 | 8 | 100 |
| b60 | 98.304 | 456 | 28.4 | 8 | 50 |
| gb200 | 2500 | 8000 | 900 | 4 | 900 |
| gb300 | 2500 | 8000 | 900 | 4 | 900 |
| h100_pcie | 756.5 | 2000 | 64 | 8 | 50 |
| h100_sxm | 989 | 3350 | 450 | 8 | 50 |
| h200_sxm | 989 | 4800 | 450 | 8 | 50 |
| l4 | 121 | 300 | 32 | 8 | 25 |
| l40s | 362.05 | 864 | 32 | 8 | 50 |
| rtx_pro_6000_server | 467.800534963698 | 1792 | 64 | 8 | 50 |
| vr_nvl72 | 4000 | 19200 | 1500 | 4 | 1500 |

`SYSTEMS` 保存上游设备字段，`DEVICES` 提供可执行的设备。缺少 FP32 标量字段时，IFSim 使用以下假设（TFLOPS）供用户替换：A100 两版 19.5、A30 10.3、H100 PCIe 51、L4 30.3、L40S 91.6、B60 12.28。B60 的 FP8 回退未当作原生算力。FP4 仅作规格记录。INT8 等低比特权重仍沿用下表的计算口径。

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1
ifsim search examples/models/qwen3.8-27b --device b200 --cards 16 --system-topology node
ifsim search examples/models/qwen3.8-27b --device gb200 --cards 144 --system-topology rack
```

默认不推断网络。node 采用每节点卡数和每卡跨节点速率，假设各卡拥有独立网络带宽。rack 仅用于具备统一机架内互联且提供跨架速率的系统，将整架作为一级域。不能与手动网络三参数同时使用。共享 NIC 或其他布线应手动设置带宽。查看 [B200 逐算子明细](hybrid.md)。

## 存储与计算分开设置

1.3 新增 [量化、反量化与混合精度](precision.md)。用 `--quant nvfp4` 或 `--dtype nvfp4` 启用原生 NVFP4。以下为历史简化参数，供复现旧报告。

| --dtype | 权重字节 | 矩阵峰值 |
| --- | ---: | --- |
| bf16 / fp16 | 2 | BF16 |
| fp8 | 1 | FP8 |
| int8 / int4 | 1 / 0.5 | BF16，假设权重量化 |

`--kv-dtype` 可取 bf16、fp16、fp8、int8。两项均默认 bf16，不继承检查点的 quantization_config。上述旧模式按 2 字节激活、BF16 注意力估算。可用 `--quant` 计入线性层缩放和解包，用 `--kv-group-size` 计入 8 位 KV 的缩放与转换。
