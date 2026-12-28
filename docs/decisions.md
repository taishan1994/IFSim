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

## v2.8.33 用重新定价后的窗口计算重叠

按各 EP Rank 的真实行数分别试算融合、事务、流水、启动及外部资源预留，重新选耗时最长的 Rank。最终时序以该层实际保留下来的专家核为准。令 `C[i]` 为它们的总毫秒数。一个网络引擎同时面对 `D[i+1]` 和 `R[i−1]`，二者串行，总隐藏量为 `overlap × min(C[i], D[i+1]+R[i−1])`，按各自原时长比例分摊。边界缺项取零。Rank 试算使用独立的局部缓存，整段访问的影响以最终窗口为准。

Ring 的一个报文用时为 `T/(P−1)`，按 `step_pairs` 把最终 Attention 耗时分配到 P 步。前 P−1 步各自只抵扣当步计算与报文耗时中较小的部分，末步不能抵扣。`hidden_ms + ms = network_raw_ms` 对每个核成立。关闭物理网络细化时仍对基础网络价应用这个规则。

两层 EP2、256 Token、三分块、完全允许重叠、网络启动 2 μs 的算例中，最终专家总耗时 0.9786 μs。同时预留 90% 的 HBM 与计算后约 9.5967 μs。两种情况下隐藏总量均不超过窗口，通信字节不变。

## v2.8.34 让不排空 PP 主动选择满足双约束的分块

`experiment.pipeline.streaming=True` 时，`target_tpot_ms` 保护解码中的逐 Token 间隔，`target_ttft_ms` 给首 Token 设置相对于到达时间的期限。每次先试原上限，再按间隔可行性二分缩短 Prefill，并比较可用的 CP 布局。若连一行也放不下且有解码在等待，会尝试纯 Decode。

每个候选都重算 KV 预留、外部导入、图池及 DMA 影响。Stage 的开工时刻取前级完成及本级可用的较大值。在途请求的下一次 Decode 需要走完候选占用后的各级。未完成首 Token 的请求按剩余输入单独试排。只有选中的候选提交图池、迁移和随机接受序列。预览按最大回滚量预留，未来尚未到达的请求和后续动态带宽变化不在预测内。

`timeline[i]["chunk_decision"]` 记录各次 `trials`、布局和预计超限毫秒数。冲突时在已试候选中先最小化最坏 ITL 超限，再比较 TTFT 超限及单位 Token 时间。二分假设局部单调，不能给出非单调全局最优证明。最终达标以提交后的 Token 时间为准。

测试使用 B200 上的 Qwen3.8-27B，A 为 16→6，B 在 0.1 ms 到达，2048→2。预算 4096，分块上限 2048，目标 ITL 10 ms、TTFT 65 ms。PP1 第一次混合时 B 取 398 行，PP2 在 A 仍在途时取 415 行，均达标。另按硬件感知模式复核 8192→1024、C=7、70 个请求的固定策略，第 1026 轮有 5 行 Decode 和 16,379 行 Prefill，耗时 521.674 ms。

## v2.8.35 区分服务达标与工作量等价

通过 `certify` 约束候选的服务水平与工作量。未开启限制时保留原候选集，日志仍提供 `workload`。示例如下。

```python
import ifsim as s

model = s.Model(128, 2, 8, 2, 16, 256, 512, 4096, experts=8, top=2, expert_dim=256)
device = s.DEVICES["b200"]
routes = [[list(range(8))], [list(range(8))]]
variants = {
    name: dict(integrated=dict(trace=True, routing=dict(
        routes=routes, replicas=[[0, 1]], overflow=name)))
    for name in ("drop", "reroute")
}
log = []
results = s.search(model, 2, batches=[1], device=device, prompt=16, output=4,
    max_tpot_ms=30, integrated=True,
    certify={"plans": [{"ep": 2}], "max_itl_ms": 30, "log": log,
             "variants": variants,
             "workload": {"zero_drop": True, "require_routes": True,
                          "no_truncation": True, "no_downgrade": True,
                          "required_checks": ["integrated.kernels"]}})
for row in log:
    print(row["variant"], row["status"], row["cases"]["base"][0]["workload"])
```

本例的总意向数为 `2 个 EP 源 × (16 个输入 + 3 个 Decode) × 2 层 × Top-2 = 152`。丢弃方案保留 66 次，缺少 86 次。改派方案执行了全部 152 次，满足零丢弃，仍会记录 86 次改派。

- `max_tpot_ms` 检查每请求平均间隔。`max_itl_ms` 检查所有相邻 Token 的最大差。仅有最大间隔摘要时记录 `max_only`，没有第二个 Token 时返回 `itl_ms=None`、`no_samples` 和样本数 0。旧 TPOT 数值字段保留兼容占位。存在多 Token 且无法核实间隔时严格 ITL 约束会拒绝。
- `zero_drop` 排除专家分派丢弃和未完成请求，`require_routes` 核对已声明路由的意向与实际数量。另取单层、只输出首 Token 时，64 次意向中完成 24 次，即缺失 40 次。改派可能补满行数，`no_reroute` 可进一步排除改派。
- `no_truncation` 核对可见的上下文截断和请求输出缺口。`no_downgrade` 排除显式降级、回退及研究者通过 `downgraded_variants` 指定的方案。这里只核验可观测工作量，不推断语义质量。
- `required_checks` 中的校验必须实际执行并通过，跳过和缺失均记录为 `unchecked`。例如需要逐核凭证时应打开追踪。
