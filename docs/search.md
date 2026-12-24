# 搜索部署方案

## 固定方案

在仓库根目录安装后运行。默认设备 H100 SXM，输入 512、输出 128，权重与 KV 都使用 BF16。

```bash
python -m ifsim predict examples/qwen3-8b --tp 2 --batch 4 --json
```

JSON 返回一个数组，包含 plan、全局 requests、各 PP 阶段 stages（字节）、peak_gib、fits、ttft_ms、tpot_ms、output_tps 和两阶段逐算子耗时。固定方案超出容量仍返回分解，并以退出码 1 结束。

## 四卡 Qwen3‑8B

```bash
python -m ifsim search examples/qwen3-8b --cards 4 --batches 1 4 16 --prompt 2048 --output 256
```

<!-- qwen -->

加上 `--objective latency` 按单请求总耗时排序。下表使用相同候选集合。

<!-- latency -->

吞吐优先允许更高并发，延迟优先倾向于小批量。比较相同业务负载时要先看全局请求数。若需严格固定并发，按下面的 Python 示例过滤。

## 八卡 DeepSeek‑V3.2

```bash
python -m ifsim search examples/deepseek-v32 --cards 8 --dtype int4 --batches 1 4 --prompt 4096 --output 128
```

<!-- deepseek -->

这里假设所有矩阵都可按每个参数 0.5 字节存储。该结果不能证明某个量化检查点可直接运行。建议增加预留，并同时查看 [MoE](moe.md) 和 [DSA](dsa.md) 的假设。

## 约束和排序

枚举恰好用满指定卡数的全部整数分解，剔除形状不合法、任一阶段超显存或超出延迟上限的方案。在指定 batch 集合内查找，默认集合为 1、2、4、8、16、32、64。吞吐模式按全局输出速度降序，同分优先 TTFT 更短者。命令行默认显示前五个，可用 `--limit` 调整。

```python
from ifsim import Model, search

model = Model.from_hf("examples/qwen3-8b")
plans = search(model, 4, batches=[1, 2, 4, 8, 16], max_ttft_ms=300,
               max_tpot_ms=10, objective="throughput")
best = next((r for r in plans if r.plan.requests == 16), None)
print(best.plan if best else "无满足条件的方案")
```

命令行用 `--max-ttft-ms` 和 `--max-tpot-ms` 设置约束。没有可行解时返回空数组（JSON）或提示，退出码 1。参数不合法时退出码 2。

[搜索源码](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/planner.py)
