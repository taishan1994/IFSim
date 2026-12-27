# 端到端精细计价

使用 `import ifsim as s`。本页所有时间都是给定工作负载、硬件峰值和调度策略下的理论值。新开关 `integrated=True` 使用自动策略。未开启时保持历史路径，原有 `theory` 参数仍可单独生成对照报告。

## v2.8.1 编译阶段统一计价

在 `predict`、`analyze`、`search` 使用同一个 `integrated` 参数。命令行使用 `--integrated` 或 `--integrated-config config.json`。设为 False 或不传关闭，True 等价于自动配置，`{'auto':False}` 只启用显式设置。每次调用独立，嵌套 Worker 继承同一策略。

```python
m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
x = s.predict(m, prompt=16, output=4, exact_decode=True,
              integrated={"auto":False, "kernel_us":0.1, "trace":True})
print(x.execution["integrated_trace"][0]["summary"])
print(x.ttft_ms, x.tpot_ms, x.output_tps)
```

每个 Prefill 分块、混合轮和 Decode 位置先按实际层次、分片、精度和局部行数编译一次，核对时间之和，然后替换对应算子的价格。每个本地内核可额外指定设备侧固定启动微秒数 kernel_us，默认 0，与 CUDA 主机提交分开。未融合时每相增量等于本地内核数乘 kernel_us 除千。结果写入 `prefill_work` 和 `decode_work` 的 integrated_ 字段，动态回放查每轮 work。trace 开关保留逐核明细。未开启精确 Decode 时遵循原有按区间中点采样。所有候选先计价后检查约束，显式附加的 theory 报告不重复计费。
