# 跨服务路径计价

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

## v2.13.0 视觉、LoRA 与混合层进入动态批次

静态接口 `experiment.multimodal` 保持原样。动态调用在请求字典里附上 `vision`、`image_id`、`adapter`、`encoder`，通用 Planner 在构建请求前处理，不改变原有 `Request` 的签名。无附加输入时执行原有纯文本路径。相同图片形状和单一适配器也可以将 `experiment.multimodal` 直接传给一批请求。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
cfg = dict(inputs=dict(load_gbs=32, adapter_capacity_bytes=2048,
    adapters=[dict(id="a", rank=2, cold=True)]), timeline=True)
vision = dict(height=32, width=32, patch=8, merge=2, hidden=32, layers=2)
r = s.predict(m, s.Plan(pp=2), device=s.DEVICES["b200"], prefill_chunk_size=2,
    requests=[dict(id="x", prompt=16, output=4, vision=vision, image_id="photo-1",
                   adapter="a")], integrated=cfg)
print(r.metrics["inputs"])
```

图像沿高宽分别上取整再合并。上例 16 个 patch 投影成 4 个文本位置，总长 20，分成 10 个 Prefill 块。编码器权重是 `2 × (3p²d + 12Ld² + dh)` 字节。每层视觉注意力工作量 `4 × 图片数 × patches² × d`，另计 QKV、输出、FFN 和投影 GEMM。相同形状在一批内合并，已编码请求后续分块跳过图像工作。图像标识、形状、适配器版本和原始命名空间共同构成缓存身份，缺少图像标识时只允许请求自身复用。

对同一 LoRA 按实际查询行数 t 合批，每份权重 `2r(k+n)` 字节，计算量 `2tr(k+n)` FLOP，两次 GEMM 用与主模型相同的理论计价器。默认沿逐层布局分配，也可指定 `stage` 或 `copies`。上例两份各 1024 B，首轮从冷态加载 2048 B。驻留按副本和 EP 秩隔离，容量不足先逐出最久未用的非活动适配器，同时工作集超过预算则该批不可行。试排不会提前加载或淘汰。P、D 独立实例分别持有一份。

外部编码器可给 `encoder=dict(tokens=4,hidden=32,layers=2,ready_ms=1)`，模型将 1 ms 作为首个相关批次需等待的剩余时长，每层交叉注意力增加 `4 × 查询行数 × 4 × 32` FLOP 及相应读写。该接口假设外部已经提供 K/V。图像、LoRA、交叉注意力均计入工作区、提交和批次时长，支持显式混合层及流式 PP。`metrics.inputs.events` 只包含已提交的批次，记录请求、编码数、分组行数、加载与淘汰、权重和工作区。
