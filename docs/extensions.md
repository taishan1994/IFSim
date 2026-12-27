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
