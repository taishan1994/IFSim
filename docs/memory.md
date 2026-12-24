# 显存预算

对每个 PP 阶段独立估算一张卡所需的字节数。任意阶段超过容量，搜索即排除该方案。

```text
total = weights + cache + activation + reserve
peak = max(total over PP stages)
```

## 常驻权重

逐个线性层累计本地输入维度 × 输出维度 × 权重字节数。专家层按全部本地专家计，包括这一批没有命中的专家。输入词表放在首段，输出头放在末段。共享词表仅在 PP=1 时可直接复用。另计每层两组归一化和末段最终归一化的权重。

## KV Cache

令 B 为每个注意力副本的批量，L 为本阶段层数，S 为输入加输出长度，w 为 KV 元素字节数。

| 类型 | 单卡字节数 |
| --- | --- |
| MHA / GQA | B × L × S × 2 × 本地 KV 头数 × 头维 × w |
| 滑窗 | 同上，S 截断到窗口 |
| MLA | B × L × S × (潜在维度 + RoPE 维度) × w |
| DSA | 在 MLA 每行上增加 index_dim × w |

以 Qwen3‑8B、TP=2、B=4、512 输入和 128 输出为例，KV 占用为 4 × 36 × 640 × 2 × 4 × 128 × 2 = 180 MiB。

如需计入分页和共享前缀，参见[分页计算](scenarios.md)。默认设置下每块一个位置，无共享。

## 激活与预留

按整段 Prefill 估算。每个 Token 留两份残差宽度，加上 QKV 和 FFN 工作区中较大者。稠密 FFN 使用三倍本地中间维度，路由分支另计分发副本和路由分数。DSA 将完整 FP32 索引分数矩阵作为候选峰值，最后与局部 logits 比较。

默认每卡另留 2 GiB，可用 `--reserve 6` 修改。估算不模拟具体分配器、图捕获、分页碎片或分块预填充。整段 DSA 分数矩阵可能显著高于分块实现。

```python
from ifsim import Model, Plan, predict
r = predict(Model.from_hf("examples/qwen3-8b"), Plan(pp=2, batch=4))
for stage, mem in enumerate(r.stages):
    print(stage, vars(mem), mem.total / 2**30)
```

[查看显存实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/planner.py)
