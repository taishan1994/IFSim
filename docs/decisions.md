# 部署决策与准入

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

## v2.8.29 锁定开放流量的外层 SLO

开放流量和 PD 在每个候选、场景配置合并完毕之后收紧验收条件。对首 Token 和相邻 Token 间隔，生效值等于用户上限与局部目标中更小的一项。局部 `None` 只表示不额外收紧。正数校验保留。候选日志 `targets[场景名]` 给出生效值，`cases[场景名]` 逐种子给出到达分母 `arrivals`。

例如 1000 QPS、10 ms、无预热的规则到达有十条请求。每个请求的输入调度费 100 μs，超过 0.01 ms 的外层 TTFT 限制。把 `target_ttft_ms` 改为 5 或置空，仍有十条未达标。`min_success=1` 时都淘汰。允许部分违约时仍按原到达队列比例计算，不对完成者另加全体必须达标的限制。

固定闭环 `max_tpot_ms` 保留最大请求平均 TPOT 语义。相邻间隔用 `token_slo={"max_itl_ms": 30}` 单独检查。

## v2.8.30 所有扩展共用最终显存判定

`experiment.lifetime` 和 `integrated.arena` 现在共用同一套逐阶段计费。扩展先移除上一轮的对齐填充与临时区物理跨度，再按新逻辑量重建。每次分配的 `resident_bytes` 与最终准入使用同一设备上限。`fits` 要求所有阶段都通过，空扩展不会使原超限方案重新入围。

给基准峰值 2,148,341,760 B 增加 4096 B，若只预留 1024 B，两条入口都超限 3072 B。把上限提高到 2,148,345,856 B 恰好可行。`theory.verification` 可独立核对阶段账单与最终峰值。

## v2.8.31 先检查 Tile 可行性，再定价

使用 `performance_model="hardware_aware"` 并指定 `integrated={"buffering": {"smem_bytes": 12288}}` 时，GEMM 和 Grouped GEMM 先逐项检查 K 维、线程、寄存器、驻留及 SMEM，再从合法集合选择耗时最低的 Tile。配置进入缓存键。额外的融合开销越界时仍保留单核路径。

对 Tile `(m,n,k)` 和每元素 `b` 字节，同时在用的级数为 `L=min(buffers,ceil(K/k))`。每个 CTA 需要 `ceil(L·k·(m+n)·b)` 字节，再应用 CUDA 分配粒度。每 SM 驻留数取线程、寄存器、SMEM 和块数上限的最小整数。以 BF16、双缓冲、K≥64 为例，16×64×32 需要 10,240 B，32×128×32 需要 20,480 B。B200 六种默认设计在 12 KiB 上限下第一种仍可运行，低于 10,240 B 时这个例子无解。独立枚举函数 `gemm_candidates` 仍采用原签名和原始 Tile 配置。此处比较基础核价，流水线与融合联合选型见后续章节。

## v2.8.32 对齐 Grouped MoE 的通信账单

`integrated={"trace": True}` 的 Grouped MoE 路径中，每个 `dispatch` 和 `combine` 都有层、块、方向和逐流 `id`。同一阶段内每个定向发送只算一次。对路由表 `F[i,j]`、隐藏宽度 `H`，派发每行 `2H+8` B，合并反向每行 `2H` B，分别在 TP 与 Prefill 分片的通道上展开。

| 字段 | 单个交换的定义 |
|---|---|
| `wire_bytes` | 所有非对角发送量之和，可按核加总为阶段流量 |
| `loopback_bytes` | 对角项，留在本 Rank，单独统计 |
| `endpoint_bytes` | 发送和接收两端之和，等于两倍线上字节 |
| `critical_bytes` | 所有 Rank 的发送量与接收量中最大的一项 |
| `local_bytes / remote_bytes` | 延续旧口径，各自为节点内、节点间的关键端点量 |

`tests/test_decisions.py` 使用两层、H=128、EP2、Top-2、每源 16 Token。每层跨卡 32 行，合计 `2×32×(264+256)=33280` B。单 Token Decode 每步 2080 B。即便通信时间被完全隐藏，流量也保留。核对 ID、端点和总量不再需要重复累加旧的汇总项。
