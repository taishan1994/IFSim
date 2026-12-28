# 事件、显存与物理路径

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

## v2.12.0 把关键路径拓展到跨轮、跨 Stage 资源竞争

在 `requests` 或转入流式队列的开放流量中启用 `integrated.timeline`。它为独立的 DP × PP 队列选择不排空流水、逐内核仲裁和完整端口竞争，自动开启事件账本。已有的 `experiment.pipeline.microbatch_size` 优先于新设置，默认使用计划的 batch。普通静态预测保留原有的阶段账本，如需强制走跨轮时钟可以指定 `required=["timeline"]`。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
r = s.predict(m, s.Plan(pp=2, batch=2), device=s.DEVICES["b200"],
    requests=[s.Request("a", 16, 4), s.Request("b", 16, 4)],
    performance_model="hardware_aware", cuda=dict(cuda_graph=True,
    capture_us=10, replay_us=5, cta_schedule=True),
    integrated=dict(timeline=dict(microbatch_size=1, reservations=[
        dict(resource="sm/0", start_ms=0, end_ms=2, fraction=1)])))
print(r.metrics["resource_clock"])
```

每个阶段按 EP 各秩的内核边界切片，CTA 完整波占用 1，尾波取 `tail_ctas / slots`。没有网格时把计算视为独占 SM 的上界。Graph 提交占 `host/副本`，HBM 和 SM 按 `hbm/卡号`、`sm/卡号` 独立计费，通信按方向竞争。外部预留为左闭右开区间，同一资源的预留总量不得超过 1。上例先提交 0.015 ms，再等卡 0 到 2 ms，服务时长只增加 1.985 ms。改成卡 2 或区间移到服务结束后则没有变化。

在下一次到达、传输相位结束、预留切换或内核完成时重分配速率。对每个资源 r 保证 `Σᵢ speedᵢ × demandᵢᵣ ≤ 1 − reservedᵣ`，逐项核对 `Σ Δt × speed = 原服务时间 + 回滚`。例如两次 DMA 在 0 和 1 ms 到达，独占需 4 和 1 ms，同端口在 0–1、1–3、3–5 ms 的第一条流速率依次是 1、0.5、1。端口独立时 4 ms 完成，完全串行需 5 ms。

分块候选复制在途队列，用空回调试算，提交后才消耗真实队列与接受路径。`metrics.resource_clock` 给出逐项服务、排队、竞争等待、峰值及提交数。可用 `timeline[i].pipeline.events[j].segments` 复原区间，核对 `metrics.event_ledger` 的提交。取消以调度边界为准，已运行的片段仍计费。流式 PP 同一阶段按 FIFO 发射，跨阶段并行，模型没有猜测驱动内部的指令交叉发射。
