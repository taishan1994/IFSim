# CTA 驻留、SM 抢占与 CUDA Graph 显存池

这一层位于算子耗时估算和请求调度之间。给定一个内核的网格、资源需求和独占耗时，先求每个 SM 能同时容纳多少个线程块（CTA），再求部分 SM 暂时不可用时内核何时完成。另一条路径跟踪 CUDA Graph 为回放保留的显存，影响同卡能放下的 KV Cache 和请求数。

全部计算可以离线完成，无需安装 CUDA 或实测。线程块形状、编译后的寄存器需求、抢占策略和图内临时分配都依赖实现。结果描述给定假设下的情景，不能凭 GPU 型号推断驱动的真实行为。

## 在 Planner 中复现

在仓库根目录执行以下命令。三个抢占策略与三个显存池策略交叉搜索，共九种组合。固定单卡 B200、BF16、一个请求，输入 8192，输出 1024。

```bash
python -m ifsim search examples/models/qwen3.8-27b --device b200 --cards 1 --batches 1 --prompt 8192 --output 1024 --cuda-graph --graph-pools off private shared --sm-preemption-modes off drain suspend --preempt-op gate_up --preempt-sms 64 --preempt-layer 0 --preempt-phase prefill --preempt-at-us 0.5 --preempt-duration-us 50 --switch-us 0.1 --limit 9
```

运行 `python examples/models/qwen3.8-27b/sm_residency.py` 可重建同目录的 `b200-sm-residency.csv`。下面只查看一次授权给高优先级任务的情景。

```python
from ifsim import CudaConfig, DEVICES, Model, Plan, predict

cuda = CudaConfig(
    cta_schedule=True, cuda_graph=True, graph_pool="private",
    sm_preemption="suspend", preempt_op="gate_up", preempt_layer=0,
    preempt_phase="prefill", preempt_sms=64, preempt_at_us=0.5,
    preempt_duration_us=50, switch_us=0.1,
)
r = predict(Model.from_hf("examples/models/qwen3.8-27b"), Plan(),
            device=DEVICES["b200"], prompt=8192, output=1024,
            cuda=cuda, kernel_details=True)
op = next(k for k in r.chunk_report[0]["kernels"] if k["op"] == "gate_up")
print(op["cta"], r.execution["sm_totals"], r.peak)
```

默认关闭新增模型。开启 `cta_schedule` 或启用抢占会将 ideal 切到 [hardware_aware](execution.md)。比较抢占策略时，基线也要开启驻留计算，避免把执行模型变化归因于抢占。搜索 `sm_preemption_modes` 会统一开启驻留计算，还可通过 `preempt_sm_counts` 扫描借用的 SM 数量。

## 第一步，求每个 SM 的驻留上限

设每个 CTA 有 t 个线程，每线程 r 个 32 位寄存器，每块共享内存 s 字节。定义向上对齐函数和 Warp 数。

$$
A(x,u)=u\lceil x/u\rceil,\quad W=\lceil t/32\rceil
$$

每个 Warp 单独对齐寄存器数，每个 CTA 单独对齐共享内存。配置项 `register_unit` 和 `shared_unit` 默认分别为 256 个寄存器和 256 字节。

$$
G=W A(32r,u_g),\quad H=A(s,u_h)
$$

SM 的块数、线程数、寄存器和共享内存上限分别记为 L、T、U、M。共享内存用量为零时省略最后一项。驻留数为零的候选不可行。

$$
R=\min(L,\lfloor T/(32W)\rfloor,\lfloor U/G\rfloor,\lfloor M/H\rfloor)
$$

第 0 层 FFN 的 gate_up 合并两路投影。选中 128 × 256 × 64 的双缓冲 Tile，每块 256 线程，假设每线程 160 个寄存器。每块占 8 个 Warp、40960 个寄存器和 98304 字节共享内存。四项上限分别是 32、8、1、2。因此瓶颈是寄存器，每个 SM 同时只能运行 1 块。

## 第二步，求波次和尾波

网格有 B 个 CTA，设备有 S 个 SM。各块等时，按 SM 编号轮流发放。独占耗时为原执行模型给出的 T₀，单位为微秒。

$$
N=\lceil B/(SR)\rceil,\quad B_{tail}=B-(N-1)SR,\quad d=T_0/N
$$

本例 B = 64 × 136 = 8704，S = 148，共 59 波，最后一波 120 块。独占耗时 1711.276032 µs，平均每波 29.004679 µs。GEMM 和 Grouped GEMM 使用所选 Tile，已有的尾波折损只计一次。分块 Attention 复用已有 CTA 数、共享内存和基准耗时，默认假设每块 128 线程、每线程 96 个寄存器，可通过 `attention_threads` 和 `attention_registers` 修改。普通逐元素算子没有强行套用这个网格。

## 第三步，借出部分 SM

每次匹配 `preempt_op`、层号和阶段的网格执行时注入一次资源占用。默认层号为空，会匹配所有层。混合批次归入 prefill。到达时间 a 相对当前内核起点计，超过或等于独占耗时则跳过。在波边界到达时按新一波已经发放处理。这是外加的高优先级工作量，不会在请求队列中生成新请求，也不会驱逐请求的 KV。

令 P 为借出的 SM 数，取编号最小的 P 个。当前波序号 i 从零开始，b 为当前波原本的完成时刻，C 为当前波的块数，J 为受影响的块数。

$$
i=\lfloor a/d\rfloor,\quad b=(i+1)d,\quad C=\min(SR,B-iSR)
$$

$$
J=P\lfloor C/S\rfloor+\min(C\bmod S,P)
$$

|策略|高优先级任务可用 SM 的时刻|保存状态 X|
|---|---|---|
|off|无借用|0|
|drain|当前块完成后再切换，b + c|0|
|suspend|立即暂停并保存，a + c|J × (4G + H) 字节|

设 HBM 带宽为每秒 F 字节，单向固定切换开销为 k 微秒，借用时长为 h 微秒。单向切换时间 c 和被借用槽位的总暂停时间 D 为

$$
c=k+10^6 X/F,\quad D=h+2c
$$

保存和恢复合计传输 2X 字节，峰值仅保留 X 字节。暂停中的块回到原 SM 继续。尚未发放的块可以重新分配。设其中 q 块交给正常槽位，剩余 Q − q 块交给归还的槽位。

$$
T_f=b+\lceil q/((S-P)R)\rceil d
$$

$$
T_s=b+D+\lceil (Q-q)/(PR)\rceil d
$$

没有分配块的队列不参与比较，没有槽位的队列不能接收块。当前波完成时间为 drain 的 b 或 suspend 的 b + D。实现利用两个队列完成时间的单调性，二分寻找使最晚完成时间最小的整数 q，包含当前波的完成约束。超出 T₀ 的部分计入内核耗时，再沿关键路径传播到 TTFT 和 TPOT。

### 为什么更早让出 SM，原请求却没有更快完成

本例在 0.5 µs 时借用 64 个 SM，持续 50 µs，单向固定开销 0.1 µs。暂停时需保存 64 × (40960 × 4 + 98304) = 16 MiB，往返 32 MiB。按 7700 GB/s 计算，单向切换约 2.279 µs。

|策略|SM 可用时刻 µs|原内核新增 µs|TTFT ms|TPOT ms|
|---|---:|---:|---:|---:|
|off|—|0|261.463158|7.099072|
|drain|29.104679|29.004679|261.492163|7.099072|
|suspend|2.778859|29.004679|261.492163|7.099072|

原有 59 波仅剩 28 个空槽，两种策略下都无法按原时间完成。多给一波后，两组槽位都能处理完剩余任务。提前让出 SM 改善了高优先级任务的启动时间。注入只发生在首层 Prefill，所以这次 Decode 的 TPOT 不变。CUDA Stream 优先级本身不保证能暂停运行中的 CTA，suspend 用于估算假定支持保存和恢复时的代价。

## 第四步，核算图私有显存池

[CUDA Graph 提交模型](cuda-streams.md)控制捕获和回放时间。开启 `cuda_graph=True` 后，`graph_pool` 独立控制临时显存如何保留。每个 DP 副本独立记账，按 EP 和 PP 对应卡分别核算。对图签名 g，把原 activation 临时预算与 `graph_extra_bytes` 相加，再按 `pool_alignment` 向上取整，默认额外 0 字节、对齐 256 字节。每个签名保留历次需求最大值 H₍g₎。

|策略|保留字节|假设|
|---|---|---|
|off|0|沿用当前轮临时显存预算|
|private|各签名高水位之和|不同签名使用独立地址空间|
|shared|所有签名高水位的最大值|回放互斥、生命周期和顺序允许安全复用|

图内临时区已计入池后，当前轮不再重复计 activation。未捕获的 eager 轮次要同时容纳原临时区和已保留的池。单卡预算如下。

$$
M_{total}=M_{weights}+M_{KV}+M_{reserve}+M_{activation}+M_{pool}+X
$$

本例 private 最终保留约 993.974 MiB，shared 保留 993.5 MiB。使用 suspend 时两者峰值均约 53.79027 GiB，因为保存状态发生在 Prefill，后续 Decode 图尚未分配。不能把不同时间的最大值直接相加。

静态预测保守使用完整 KV 预算。连续批处理在候选轮次先试算容量，实际执行才提交池增长，迁移目的端也需满足容量。图缓存不淘汰，未建模驱动元数据、碎片或真实编译器的缓冲区复用。

## 查看结果

- 内核明细 `cta` 中的 `limits` 和 `limiting` 展示驻留瓶颈，`release_us` 从内核起点计算，减去 `request_us` 才是借用方等待时间。原任务只增加 `delay_us`。
- 静态结果查看 `execution.sm_totals` 和 `execution.cuda_totals.pool_bytes_by_stage`。动态回放查看 `metrics.sm`、`metrics.cuda.pool_bytes_by_replica` 和逐轮 `cuda.pool_growth_bytes`。
- SM 抢占计数与请求级抢占分开。此处未模拟 Warp 指令发射、驱动调度细节或多个独立计算流的真实并行执行。
