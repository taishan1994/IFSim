# 显存预算

预留 HBM 前缀池并估算 DRAM、NVMe 卸载与回读，参阅[多级缓存容量公式](prefix-cache.md)。

结合 CP、PCP 或 DCP 部署时，参阅[分片迁移、嵌套 Split-KV 和 MLA 计算实例](sharded-kv.md)。

[MoE 专家负载、Grouped GEMM 与 EP 流水线](moe-pipeline.md)说明专家权重、分发缓冲、最慢卡耗时及可隐藏通信的计算方法。

对每个 PP 阶段独立估算一张卡所需的字节数。任意阶段超过容量，搜索即排除该方案。

```text
total = weights + cache + activation + reserve + graph_pool + checkpoint
peak = max(total over PP stages)
```

开启[图显存池和 SM 抢占](sm-residency.md)后，图内临时区转入 graph_pool，未捕获轮次仍计 activation。checkpoint 只计当前暂停的 CTA 保存状态。两项默认均为零。

## 常驻权重

逐个线性层累计本地输入维度 × 输出维度 × 权重字节数。专家层按全部本地专家计，包括这一批没有命中的专家。输入词表放在首段，输出头放在末段。共享词表仅在 PP=1 时可直接复用。另计每层两组归一化和末段最终归一化的权重。

## 混合模型状态

[Qwen3.8-27B](hybrid.md) 按 PP 段的实际层序计数。下表中的 L 只取该段全注意力层数。每个 GDN 层额外占用 B × (4 × 本地值头数 × 键维 × 值维 + 2 × 本地卷积通道数 × 卷积槽数) 字节。调整 KV 精度不改变这些状态的宽度。分块工作区计入 activation，固定状态计入 cache。

## DSA 临时空间

[DSA 成本模型](dsa-costs.md)中，Radix 排序的额外 ID 缓冲、跨头共享的位置与掩码缓冲及 Split-KV 归约结果在不同阶段使用。串行执行时按峰值复用，计入 activation。Bitonic 的共享内存单独校验，不占用这部分 HBM 工作区。

## KV Cache

[上下文分片](context-parallel.md)时，每卡每页仍为 block 行。下文逻辑页跨度改为 block × CP × DCP，完整共享页也按此跨度判断。PCP 保留副本。GDN 状态单独计费，Ring 缓冲与分布式归约工作区进入 activation。

[滑动窗口 MLA 与 DSA](window-fusion.md)按窗口限制常驻行数，索引器与主核共用页表。每个 Prefill 块仍需展开块内所有新行和至多 W−1 行历史。跨查询融合只在 CTA 内暂存掩码和位置，不改变常驻 KV 容量。

令 B 为每个注意力副本的批量，L 为本阶段层数，S 为实际写入的最大位置数（输入长度 + 输出长度 − 1，最后生成的 Token 不再送回模型），w 为 KV 元素字节数。

| 类型 | 单卡字节数 |
| --- | --- |
| MHA / GQA | B × L × S × 2 × 本地 KV 头数 × 头维 × w |
| 滑窗 | 同上，S 截断到窗口 |
| MLA | B × L × S × (潜在维度 + RoPE 维度) × w |
| DSA | 在 MLA 每行上增加 index_dim × w |

以 Qwen3‑8B、TP=2、B=4、512 输入、128 输出和 16 行一页为例，639 行向上对齐到 640 行，KV 占用为 4 × 36 × 640 × 2 × 4 × 128 × 2 = 180 MiB。

如需计入分页和共享前缀，参见[分页计算](scenarios.md)。默认设置下每块一个位置，无共享。

## 激活与预留

按整段 Prefill 估算。每个 Token 留两份残差宽度，加上 QKV 和 FFN 工作区中较大者。稠密 FFN 使用三倍本地中间维度，路由分支另计分发副本和路由分数。DSA 将完整 FP32 索引分数矩阵作为候选峰值，最后与局部 logits 比较。

默认每卡另留 2 GiB，可用 `--reserve 6` 修改。[模型级分块](chunked.md) 按各轮工作区峰值估算，完整保留请求的缓存预算。估算不模拟具体分配器、图捕获或分页碎片。

```python
from ifsim import Model, Plan, predict
r = predict(Model.from_hf("examples/models/qwen3-8b"), Plan(pp=2, batch=4))
for stage, mem in enumerate(r.stages):
    print(stage, vars(mem), mem.total / 2**30)
```

[查看显存实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/execution_engine/memory.py)
