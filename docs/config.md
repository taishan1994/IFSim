# 模型、硬件与精度

## 从本地配置创建模型

```python
from ifsim import Model, Plan, Device, predict
model = Model.from_hf("examples/qwen3-8b")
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

覆盖 Llama、Mistral、Qwen2/3 稠密版、Mixtral 和 DeepSeek V2/V3/V3.2 的常见 SiLU 解码器形状。缺失 model_type 时按通用形状处理。混合注意力、视觉编码器、MTP 和自定义层不在估算范围。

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

## 存储与计算分开设置

| --dtype | 权重字节 | 矩阵峰值 |
| --- | ---: | --- |
| bf16 / fp16 | 2 | BF16 |
| fp8 | 1 | FP8 |
| int8 / int4 | 1 / 0.5 | BF16，假设权重量化 |

`--kv-dtype` 可取 bf16、fp16、fp8、int8。两项均默认 bf16，不继承检查点的 quantization_config。激活按 2 字节，注意力核心取 BF16 算力。未计量化比例因子、重排和解包，低比特模型应留出额外显存。
