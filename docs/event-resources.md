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

## v2.12.1 让显存生命周期影响调度

`integrated.arena.mode` 默认 `legacy`。`reserved` 和 `simultaneous` 开启张量生命期与精确 Decode，动态请求默认转到上述流式时钟。静态预测同时返回两组逐 Stage 结果，准入只使用所选口径。

- `reserved_bytes` 在各轮工作区上叠加终态 KV 的保守预留。
- `simultaneous_bytes` 对每轮的实际上下文、页表、GDN 状态、权重、检查点、同时存活的工作区和已增长的图池做分页，再取各卡峰值。
- `execution.residency.rounds` 按轮列出有效长度、KV、图池和总字节。`integrated_memory` 还区分 `used_bytes`、`reserved_bytes`、额外空洞和尾部连续余量。动态流式 `simultaneous` 默认按需扩展 KV，显式 `kv_lookahead`、推测候选与在途页仍需预留。参数相同的 TP/CP 副本沿用代表卡上界。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
cfg = dict(arena=dict(mode="simultaneous", page=256))
x = s.predict(m, prompt=16, output=4, device=s.DEVICES["b200"], integrated=cfg)
print(x.execution["residency"])
```

以本章小模型、单卡、块长 1 为例，每个新增位置占 `2 层 × 2 份 K/V × 2 头 × 16 维 × 2 B = 256 B`。输入 16、输出 4 只回送 3 次，终态与首轮相差 768 B。若工作区峰值在首轮，容量卡在逐轮峰值，保守口径会拒绝。块长 16 时相差整页 4096 B。

每个实体张量从生产内核开始持有到最后读取结束，共享视图只增加引用。`release_us` 给局部工作区增加释放延迟，First Fit 分配时先释放同一时间到期的块，再找对齐后的连续空间。`tensor_live_i` 是存活量，`tensor_extent_i` 是所需连续地址范围。6 B 的池中同时分配三块 2 B，释放首尾后空闲 4 B，最大空洞只有 2 B。释放相邻两块才能容纳一块 4 B。别名和内碎片见 `arena` 的 `trace`。工作区使用地址范围和算子专用工作区的较大者，Graph Pool 捕获后由池持有相应工作区。

流式请求可用 `arena.leases=[dict(bytes=1048576, start=0, end=10, cancel_ms=1, delay_ms=2)]` 模拟已有外部任务。候选从发射到预计完成期间与这些占用相交时保守占用对应地址范围。若放不下，等待到最近的释放事件再试，不提交图池、路由或 KV。此例最早在 3 ms 释放。`metrics.residency.wait_ms` 统计等待，`source_pins` 记录跨 DP/EP 复制源页从入队到写回结束的持有区间。外部租用使用流式时钟，局部张量的释放延迟只参与本次工作区定容，跨轮外部占用应使用 `leases`。

## v2.12.2 让所有传输共享一套物理资源

`integrated.network.links` 用 GB/s 描述有向物理链路，`paths` 为业务指定路径。名称相同表示同一容量约束，独立收发需使用不同名称。已有的 GPU 端口、节点 NIC、HBM 和 PD 总带宽继续生效。在旧参数之外增加交换资源，未匹配的路径沿用原拓扑。支持 `tp`、`pp`、`cp`、`ep`、`pd`、`return`、`draft_tx`、`draft_rx`、`import`、`migrate`、`offload`、`prefetch`、`peer` 和通配符 `*`。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
pd = s.PDConfig(trace=True, request_count=2, prefill_instances=2, decode_instances=2)
net = dict(links={"a":0.01, "b":0.01}, paths=[
    dict(kind="pd", src=0, links=["a"]), dict(kind="pd", src=1, links=["b"])])
x = s.predict(m, device=s.DEVICES["b200"], pd=pd, prompt=16, output=4,
              integrated=dict(network=net, required=["paths"]))
print(x.metrics["payload_bytes"], x.metrics["path_bytes"])
```

`src` 和 `dst` 是非负端点编号或 `*`。匹配先看业务，再按具体端点个数排序，同分取先声明者。集合编号为单副本物理秩，Grouped EP 按专家组内秩，PD 按各池内 `worker × 每实例卡数 + 本地 GPU`，迁移按 DP/PP/EP 物理序，导入两端各自从 0 编号。Draft 使用目标副本和提议池 worker。卸载和预取按 GPU 与主机节点编号。

若路径 e 上所有业务的速率为 `vᵢ`，分流比例 `wᵢₑ`，约束为 `Σ vᵢ wᵢₑ ≤ Bₑ × 10⁶ B/ms`。同时占用多跳的直通传输取最紧约束，集合还可使用 `store_forward` 逐跳串行。上例每路载荷 4096 B，分开时并行 0.4096 ms。将路径换成 `[dict(kind="pd", links=["a","b"])]` 后两路共享两个瓶颈，总时钟 0.8192 ms，每一跳 8192 B，端到端载荷仍为 8192 B。

- 静态集合的 `integrated_wire_bytes` 统计一次发送，`integrated_path_bytes` 逐显式链路统计。逐内核 `path_bytes` 提供明细。
- 动态请求默认开启流式时钟，`resource_clock.path_bytes` 积分实际占用。迁移、导入和计算内核按可用带宽仲裁。Draft 在 dispatch 时先预订传输窗口，其余业务使用残余带宽。
- PD、缓存和计算用于同一个事件队列，`metrics.path_bytes` 汇总有向链路占用，`prefix_cache.link_bytes` 可单独核查缓存与传输。集合已被计算隐藏的部分保留原始字节账，跨业务动态竞争按暴露的核区间计，所以隐藏流量的完整时间分布仍是近似。
