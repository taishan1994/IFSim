# 跨服务路径计价

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

## v2.13.0 视觉、LoRA 与混合层进入动态批次

静态接口 `experiment.multimodal` 保持原样。动态调用在请求字典里附上 `vision`、`image_id`、`adapter`、`encoder`，通用 Planner 在构建请求前处理，不改变原有 `Request` 的签名。无附加输入时执行原有纯文本路径。相同图片形状和单一适配器也可以将 `experiment.multimodal` 直接传给一批请求。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
cfg = dict(inputs=dict(load_gbs=32, adapter_capacity_bytes=2048,
    adapters=[dict(id="a", rank=2, cold=True)]), timeline=True)
vision = dict(height=32, width=32, patch=8, merge=2, hidden=32, layers=2)
r = s.predict(m, s.Plan(pp=2), device=s.DEVICES["b200"], prefill_chunk_size=2,
    requests=[dict(id="x", prompt=16, output=4, vision=vision, image_id="photo-1",
                   adapter="a")], integrated=cfg)
print(r.metrics["inputs"])
```

图像沿高宽分别上取整再合并。上例 16 个 patch 投影成 4 个文本位置，总长 20，分成 10 个 Prefill 块。编码器权重是 `2 × (3p²d + 12Ld² + dh)` 字节。每层视觉注意力工作量 `4 × 图片数 × patches² × d`，另计 QKV、输出、FFN 和投影 GEMM。相同形状在一批内合并，已编码请求后续分块跳过图像工作。图像标识、形状、适配器版本和原始命名空间共同构成缓存身份，缺少图像标识时只允许请求自身复用。

对同一 LoRA 按实际查询行数 t 合批，每份权重 `2r(k+n)` 字节，计算量 `2tr(k+n)` FLOP，两次 GEMM 用与主模型相同的理论计价器。默认沿逐层布局分配，也可指定 `stage` 或 `copies`。上例两份各 1024 B，首轮从冷态加载 2048 B。驻留按副本和 EP 秩隔离，容量不足先逐出最久未用的非活动适配器，同时工作集超过预算则该批不可行。试排不会提前加载或淘汰。P、D 独立实例分别持有一份。

外部编码器可给 `encoder=dict(tokens=4,hidden=32,layers=2,ready_ms=1)`，模型将 1 ms 作为首个相关批次需等待的剩余时长，每层交叉注意力增加 `4 × 查询行数 × 4 × 32` FLOP 及相应读写。该接口假设外部已经提供 K/V。图像、LoRA、交叉注意力均计入工作区、提交和批次时长，支持显式混合层及流式 PP。`metrics.inputs.events` 只包含已提交的批次，记录请求、编码数、分组行数、加载与淘汰、权重和工作区。

## v2.13.1 明确采样反馈和客户端交付的依赖

`integrated.host.feedback="async"` 兼容旧的输出 CPU 队列。`"sync"` 将 GPU 选词、跨卡合并与 ID 广播和指定的 `sample_us` 放到提交前。反分词与客户端交付继续异步执行。`sample_us` 只计一次。旧 `experiment.output_path` 和新入口共用选词公式，若同时声明同一段服务会报错。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
host = dict(feedback="sync", top_k=32, top_p=0.9, sample_us=100,
    tokenize_us=1, detokenize_us=1000, stream_tokens=2, max_pending_tokens=2)
x = s.predict(m, requests=[s.Request("a",16,4)], integrated=dict(host=host))
print(x.requests[0]["device_token_ms"], x.requests[0]["token_ms"])
```

对 R 行 logits，未聚合时 `W = ceil(V/TP)`，已聚合时 W 等于词表大小。理论标量工作量为 `R W (1 + temperature + 2 penalties + ceil(log₂ k) + 5 [p<1])`，读 `2RW` 字节。按硬件标量上限和可用 HBM 取慢者，未聚合时合并 `8 R k (TP−1)` 字节候选，广播 `4 R ceil(log₂(TP PP))` 字节。`top_p` 在这里是是否启用概率截断的工作量上界，不预测真实概率分布。同步 CPU 再计 `ceil(R/output_workers) × sample_us`。未生成 logits 的 Prefill 块没有这组开销。

每条请求按 `stream_tokens` 组包，末尾不足一包立即发出。整包共享一个客户端时间戳。`max_pending_tokens` 为空时异步任务可滞后于模型。配置上限 K 后，下一轮需要等待第 `已生成数 − K + 1` 个 Token 送达，K 不得小于包大小。例如每包两个、最多缓存两个时，第三次 GPU 计算不能越过第一包的交付边界。已经在途的投机块按块提交，可能一次超过 K。

`cancel_after_ms` 从请求到达起算，在下一个生成边界取消剩余任务，保留已经执行的 Token，正在传输的 KV 排空后释放。`cancelled` 和 `truncated_tokens` 区分已做工作与未完成请求。`output_tps` 仍统计实际输出，取消不计入有效请求，`certify={}` 将取消的候选标为失败。静态同步批次采用最早超时的统一截断点，多请求独立取消建议使用显式 `requests`。

## v2.13.2 将投机路径接到 PD 和共享前缀

`experiment.speculation` 可与 `pd`、`prefix_cache` 或两者组合。Prefill 先交付首 Token，跨池工作等待所需 KV 到达。提议可以使用本地多头、独立小模型或独立 GPU 池。指定 GPU 池时按发送、Draft 执行、接收、目标验证、回滚、提交推进，发送与接收在 PD 的同一时间轴上按 `draft_tx`、`draft_rx` 竞争物理链路。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
spec = dict(k=3, nodes=[[0,.6],[0,.4],[1,.8],[2,.4],[3,.5]],
    tree_policy={}, verify_kernel="sparse", draft=m,
    draft_pool=dict(workers=1, device="h100", dynamic_kv=True))
x = s.predict(m, device=s.DEVICES["b200"], pd=s.PDConfig(trace=True, layerwise=True),
    requests=[s.Request("a",16,7)], experiment=dict(speculation=spec),
    integrated=dict(network=dict(links={"sw":.1},paths=[dict(kind="*",links=["sw"])])))
print(x.metrics["speculation"]["states"])
```

对非均匀树显式传 `tree_policy={}`，在宽度上限和深度组合中最大化 `E[提交数] / (Draft ms + 传输 ms + 验证 ms + 预期回滚 ms)`。每个节点贡献沿根路径的接受概率乘积。验证按实际可见对、历史长度、Tile 和目标硬件重新报价，提议按各层实际宽度计算。`decisions` 给出每个候选的 `bills`。报价按单请求独占成本比较，队列和多请求竞争在选中后回放。固定树沿用指定宽度。候选试算不抽取随机路径。

`states` 按请求记录 `proposed = verified + rolled_back + pending`。`verified` 只含投机验证提交的行，`committed` 还包括首 Token 和普通 Decode。首个输入 16、输出 7、链长 2 的算例，全部接受时验证 2 次，提交 6 行，首 Token 另计。全部拒绝时验证 5 次，14 行中提交 5 行，回滚 9 行，最后一个位置用普通 Decode。两者都正好输出 7 个 Token。只有已通过验证的连续位置才能推进前缀树，最后采样的 Token 尚无新 KV。提交前遇到 `host.cancel_after_ms` 时丢弃整批未验证位置，已发出的传输和已执行的验证仍消耗资源。

`speculation.transfers` 记录独立池双向链路和计算时钟，`total_cards` 与认证库存均计入 Draft 卡数。默认独立池的传输受自身接口限制，只有配置同名物理链路才与其他池共享该资源。

## v2.13.3 统一前缀、KV、GDN 快照和动态布局

同一份 `integrated={"snapshots":{"interval":6,"namespace":"weights-v1"}}` 可配合 `prefix_cache`、PD 及开放流量 `integrated.prefix`。`block` 是每个 KV 所有者的物理页长。设逻辑页跨度为 $P=block\times CP\times DCP$，分层缓存的索引块 $B$ 必须是 $P$ 的倍数，普通流量取 $B=P$。对于包含 GDN 的层表，联合存储单元 $U=\mathrm{lcm}(B,I)$，其中 $I$ 是状态保存间隔。连续相同的前缀长为 $h$ 时最多复用 $U\lfloor\min(h,L-1)/U\rfloor$，保留最后一行用于生成。纯 KV 模型仍按 $B$，不受 $I$ 影响。

- 租户、显式共享组、请求命名空间及模型命名空间共同约束身份。开放流量使用共同前缀和变体生成合成键，PD 使用逐块 Token 序列及父节点。缓存只在各自的仿真实例内可见。
- 每单元存 $U/P$ 页 KV 和一个匹配的卷积及递归状态。以一层 GQA 加一层 GDN 为例，$P=B=4,I=6$，相同的 15 个 Token 只能复用 12 个。每行 128 B 的 KV 加上 2816 B 状态共 4352 B。两单元占 8704 B。普通流量在真实边界分段，复制到私有页计读写双向流量。PD 本地命中可以别名引用固定页，另计可变状态的保存和恢复。
- `topology={}` 配合 `read_policy="fastest"` 比较分层回读队列加剩余计算与冷算，记录 `cache_decision.cold_ms/chosen_ms`。低带宽回退到冷算。D 返回 P 发布新块与 P 到 D 交接都使用真实层表和重分片。前者按单元发布，后者按请求仅传一次最终状态。活动请求迁移使用当前位置的私有状态，保留源引用直至 DMA 完成，不回退到可共享检查点。
- `metrics.prefix_cache.layout` 和 `metrics.runs[i].prefix.layout` 给出存储几何。普通流量的尾部不足一单元的页不参与分配。模型按完整共同边界保存，不插值或从未来状态倒推。回读比较使用隔离的后缀预测，最终延迟由事件队列结算。

## v2.13.4 用同一计价模型复核异构弹性策略

开放 PD 可传 `integrated={"control":{"windows":2,"chunks":[128,512],"shortlist":2,"check_all":True}}`。分离部署可以让 P 和 D 使用不同的型号、卡数和拓扑，按实际分片权重冷加载。可切换的 `traffic.role_pool` 仍要求同构物理组并开启 `mpc`，允许在混合、分离和停机状态之间切换，按复用比例重装。两种部署都把胜出动作和分块上限应用到新的调度轮，运行中的内核不被修改。

1. 保留原预测器和快速 MPC。控制点只读已到达、已完成的历史和显式先验。普通分离池使用已闭合窗口的到达率，首窗取 `prior_qps`。MPC 使用其风险上界，避免重复计入边界请求。未知长度由显式预测、同租户历史或声明的默认值估计。
2. 从已观测到达重放之前选定的动作。预测窗口按租户权重合成新增任务，Agent 使用声明的分布和单独的 `forecast_seed` 重新抽取分支、工具失败与重试，所有候选使用相同样本。复核隔离调度队列、缓存、权重加载、图池、计算、DMA、限流、超时和计费，不复用未来分支或线上未完成状态。离线 `future` 缓存提示不能进入控制。
3. 每个首动作在窗口内保持到排空，实际每个控制点重新预测。候选先按各租户成功数缺口之和 $\sum_u\max(0,N_u s_u-G_u)$、再按失败任务数、最后按卡毫秒加权和排序。最后一项为 $C_{card}+w_q\sum q_i+w_{99}P_{99}+w_c C_{money}$，三个权重分别默认 1、1、0。读 `metrics.runs[i].control` 可见预测任务、加载量、队列、工具和实际选择。
4. 默认枚举所有首动作和分块。`shortlist` 以快速预测结果为中心按实例数差确定入围动作，`check_all` 只额外审计。`regret` 是入围胜者与全枚举最优的三项向量差，按字典序解释。未穷举时为 `None`。穷举范围仅限该离散窗口内的固定动作，不保证整条未来流量上的最优性。

两层小模型的 4 ms 例子在 `tests/test_control_review.py`。快速预测选 HH，实际执行用了 8 卡毫秒并冷载 820480 B。复核改选 H，只用 4 卡毫秒，没有冷载。异构双池、突发过载、租户饥饿、重试与无请求窗口分别验证。该方法按历史重新构建，运行成本随历史长度、动作数和窗口增加。
