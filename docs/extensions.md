# Planner 理论模型扩展

本章按版本展示可复核的计算路径。示例从仓库根目录执行，所有时间单位均为 ms，带宽以十进制 GB/s 表示。计算依赖显式参数，不需要 GPU 实测。

```python
from ifsim import DEVICES, Model, Plan, predict, analyze, search
m = Model.from_hf("examples/qwen3-8b")
p = Plan(batch=4)
r = predict(m, p, prompt=128, output=16, token_slo={"max_itl_ms": 30})
print(r.extensions["tokens"])
```

## v1.15.10 统一 Token 指标

向 predict 或 search 传入 `token_slo={}`。静态同步批次按一条代表序列逐步计算，结果在 `extensions.tokens`。连续批次、PD 和开放流量按完成的模型请求统计，结果在 `metrics.tokens`，开放流量按到达窗合并种子。原有任务级 good_qps 仍按完成窗计数。

| 约束 | 定义 |
| --- | --- |
| mean_ttft_ms | 平均首 token 等待时间 |
| mean_tpot_ms | 每请求 (末次−首次)/(O−1) 再求平均 |
| max_itl_ms / p99_itl_ms | 所有相邻 token 间隔的最大值或最近秩 P99 |

另报首间隔、P95 和按间隔数加权的均值。输出 1 不贡献间隔。新约束仅过滤结果，不修改旧的调度截止时间。

## v1.15.11 逐步复核与搜索诊断

静态 predict 指定 `review_decode=True`，或 search 传入 `candidate_log=[]` 并保留该列表。每个实际求值的候选在过滤前逐步计算，按滑窗和分页边界归集，另算中点相对误差。`decode_review` 记录各段及均值，日志标记基础时延、显存与配置错误。采用全量复算作为保守策略，复杂度随输出长度线性增加。

## v1.15.12 跨入口对照

`ifsim.crosscheck(m, prompt=32, output=4)` 以相同硬件、单请求、无前缀共享条件运行静态逐步、连续批处理和单 H。`snapshot` 记录配置与种子，`deltas_ms` 比较首 token 和步均值，`aligned` 同时检查输出间隔数与绝对误差。该基准用于同条件回归，真实异构部署无需强制对齐。
