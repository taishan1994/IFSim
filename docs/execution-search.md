# 统一执行与搜索

[上一轮验收](acceptance.md)中被拒绝的 50 组配置，现在可以用**同一组公开调用参数**重新执行。网页标记“原受限”的行可在[逐项对照表](data/paths-v222-resolved.csv)中按 R01–R50 查到原始拒绝原因和反例结果。[逐组执行证据](data/paths-v222-evidence.json)同时给出原始覆盖参数、错误输入及已提交的时间或容量记录。测试的模型为 2 层、隐藏维度 128 的合成模型，不能将这些绝对值用于估计 27B 模型。

## 逐项检查 384 组调用

从测试设置选择机制，再选择执行路径。TTFT 和 TPOT 用 ms，输出用 Token/s，显存用 GiB。第二列把当前设置与该路径的自动计价对照，第三列保持与早期 v2.8.28 快照的比较，原受限标记依据 v2.15.0 快照。

<section data-version="222" class="slo-lab ifsim-paths" aria-label="八条执行路径结果对照" data-rows='V222_PATHS' data-settings='V222_SETTINGS'>
<div class="slo-controls audit-pair">
<label>测试设置<select name="policy"></select></label>
<label>查看明细<select name="path"></select></label>
</div>
<div class="path-scroll" tabindex="0" aria-label="可横向滚动的数据表">
<table class="path-matrix">
<thead><tr><th>路径</th><th>对同路径基准</th><th>对 v2.8.28</th><th>TTFT</th><th>TPOT</th><th>输出</th><th>显存</th></tr></thead>
<tbody></tbody>
</table>
</div>
<output aria-live="polite"></output>
<details><summary>展开当前设置的 Planner 覆盖参数</summary><pre><code></code></pre></details>
</section>
<script defer src="../acceptance.js"></script>

在 376 组契约通过的结果中，222 组改变 TTFT 或 TPOT，24 组仅改变显存，130 组终端指标相同，含 8 组自动计价基准自身。原来的 50 组分别占 38、7、5 组。

可下载 [384 组结果](data/paths-v222.csv)、[原始配置](data/paths-v222-settings.json)和[正负对照](data/controls-v222.csv)。每个非旧版配置都会执行两次，第二次打开事件追踪和守恒核验。所有指标必须一致，失败或缺失项会阻止冻结。

| 动态配置 | 原受限组数 | 验收信号 |
|---|---:|---|
| output_path | 7 | 同步采样与客户端首包、尾包时刻 |
| lifetime | 7 | 物理地址峰值、延迟释放、重试等待 |
| formats | 7 | 转换时间与常驻目标字节 |
| locality | 7 | 访存链、命中、驱逐与写回 |
| pipeline.batches | 7 | 提交人数不超过本轮上限 |
| graph | 2 | 关键路径、阶段时钟和不可行依赖 |
| network.flows | 7 | 总传输时间、方向与逐跳字节 |
| multimodal.vision | 4 | 编码次数、插入行数与身份校验 |
| multimodal.adapters | 2 | 冷装载、适配器行数与权重驻留 |

**如何读数值相同的行**。微批上限为 1 时，如果 Worker 本身只有一个槽位，或者每次只有一条请求就绪，合批计划已经执行，完工时刻也可能一样。可查时间线的 `microbatch_cap` 和请求 ID。显存充足时，额外分配只改变容量余量。开放流量在低负载下受请求到达速度限制，TTFT 增加时窗口吞吐仍可能保持不变。

## 从计算到候选排名

对同一配置先建立批次与阶段图。每次发射的计算下界为各类操作数除以对应理论速率，访存下界为实际发出的字节除以带宽。可以独立推进的分支在汇合点取最晚完成时间。资源拥塞时按每个事件段分配服务率，只有进度积分达到所需工作量才能释放后继。

```text
finish(v) = earliest t with ∫[ready(v), t] speed(v,u) du ≥ service(v)
ready(v)  = max(arrival(v), max(finish(parent)))
TTFT      = first_client_token − arrival
TPOT      = (last_client_token − first_client_token) / (output_length − 1)
```

单 Token 输出不构造 TPOT 样本。客户端时钟包含输出分包。每个打开的控制项可从 `pricing.effective` 检查，兼容性集合 `pricing.applied` 仍保留。需要严格准入时增加 `certify.evidence`。以下例子让 Planner 核验实际的发射收费，并从相同的两档并发中选择达标 Token 吞吐更高的一档。

```python
import ifsim as s

model = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
log = []
plans = s.search(
    model, 1, device=s.DEVICES["b200"], prompt=16, output=4,
    batches=[1, 2], objective="good_token_throughput",
    integrated=dict(contract=True, ledger=dict(mode="charge", launch_us=2)),
    certify=dict(plans=[{}], multiple=2, keep=1, log=log,
                 evidence=[dict(capability="launch", level="checked")]),
)
print(plans[0].metrics["certificate"]["worst"]["good_token_tps"])
```

例如有两个成功请求，各输出 4 个 Token，用时 2 ms，达标输出速率就是 8 / 0.002 = 4000 Token/s。若其中一条未达标，物理输出仍是 4000 Token/s，达标输出降至 2000 Token/s。每个候选还保留卡时、能耗和费用。未指定功率时不能用零能耗参与排序。

### 为什么同一个搜索会从并发 4 改选并发 1

沿用上面的两层合成模型。每档请求数为并发的 2 倍。只增加单线程输出处理，每秒反分词 10000 个 Token，每次需要 0.1 ms。并发 1、2、4 时轮流交付，最慢请求的客户端 TPOT 分别为 0.1、0.2、0.4 ms。后两档都超过本例故意收紧的 0.15 ms 上限。下例用 Planner 的实际筛选结果检查这条依赖。

```python
def select(output_path):
    log = []
    experiment = dict(output_path=output_path) if output_path else None
    plans = s.search(
        model, 1, device=s.DEVICES["b200"], prompt=16, output=4,
        batches=[1, 2, 4], max_tpot_ms=0.15, objective="good_token_throughput",
        experiment=experiment, integrated=dict(contract=True),
        certify=dict(plans=[{}], multiple=2, keep=1, log=log),
    )
    return plans[0].plan.batch, log

before, _ = select(None)
after, decisions = select(dict(top_k=8, top_p=0.9, detokenize_tps=10000))
assert (before, after) == (4, 1)
assert [r["status"] for r in decisions] == ["accepted", "rejected", "rejected"]
```

检查 `decisions[1]["reasons"]` 可见 `base/max_tpot_ms`。核验客户端延迟可用 `certify.evidence` 指定 `capability="host"` 和 `phase="delivery"`，按请求检查设备与客户端对应 Token 之间的最大滞后。入口处理使用 `phase="ingress"`。显存检查可指定 `capability="arena"`、阶段编号 `stage` 和单位 `bytes`，返回每次提交时额外的地址跨度，不应把不同批次的峰值相加。

## 如何复核有争议的结果

### 冷装载与 LoRA 行数

单请求的适配器在一层内增加两个低秩矩阵乘法。设输入和输出维度都是 128，秩为 4，权重为 BF16，两层各部署一份，单卡权重占 `2 × 4 × (128 + 128) × 2 = 4096 B`。独立 P、D 均冷启动，共读入 8192 B。两条 16 行请求中只绑定一条，第一轮 LoRA 的计算量是 `2 × 16 × 4 × (128 + 128) × 2 = 65536 FLOP`。未绑定的请求仍可共享基座前向。

```python
x = s.predict(
    model, s.Plan(batch=2), device=s.DEVICES["b200"],
    requests=[s.Request("A", 16, 4), s.Request("B", 16, 4)],
    integrated=dict(contract=True),
    experiment=dict(multimodal=dict(adapters=[dict(id="a", rank=4, requests=1, cold=True)])),
)
event = x.metrics["inputs"]["events"][0]
assert event["adapter_rows"] == {"a": 16}
assert event["owners"]["lora"] == ["A"]
```

### 逐秩 KV 读取和选型

设 CP=2、每页 4 行、每行 80 B。选中位置 0 到 13，两秩分别读取 8 与 6 行，事务量为 640 B 与 480 B。若将 14 个位置全部放到偶数页，两个秩分别承担 1120 B 与 0 B。总字节相同，关键秩多读 480 B。合成 DSA 算例中，慢秩决定的 TPOT 从约 0.000052556 ms 增至 0.000052618 ms。复算用例是 `test_dsa_hotspot`。

```python
policy = dict(
    transactions=dict(state="cold", l2_bytes=2**20, history_page_bytes=4096,
                      sets=16, ways=4, write_back=True),
    access=dict(rank_pages=True, selected_positions=[8*(n//4) + n%4 for n in range(14)]),
    fusion=dict(replay_top=3), operators=dict(hybrid=True, dependency_ns=2),
    contract=True,
)
```

位置序列作用于显式稀疏读取。独立 Rank 页模型采用块循环分配，未显式提供选择结果时采用原有位置分布。缓存按对象或页分组，未逐地址模拟硬件真实替换策略。候选复选只对进入短名单的阶段做重放，不能把 `replay_exhaustive=0` 的结果解释成全局最优。

### 多窗口 QPS 搜索

```python
log = []
plans = s.search(
    model, 1, device=s.DEVICES["b200"], prompt=16, output=4, batches=[2],
    traffic=dict(qps=1000, duration_ms=5, arrivals="regular", warmup_ms=0,
                 min_samples=1, seeds=[1], trace=True),
    objective="sustainable_qps", qps_values=[1000, 2000],
    certify=dict(plans=[{}], log=log,
                 stability=dict(windows_ms=[10], min_tail=100, max_slope_qps=0)),
)
assert not plans
assert log[0]["qps_grid"]["unresolved"] == [1000, 2000]
```

10 ms 内最多只有 20 个到达样本。门槛设为 100 时，无法据此断言 P99 达标。队列斜率用 (期末积压 − 期初积压) / 窗长秒数计算。保留单独的到达数、窗口内完成数、输出量与排空时间。设定多个观察窗会重新执行完整请求轨迹，计算量随窗口与种子数增加。

## 复算与范围

```shell
python -m unittest discover -s tests
python tests/validate_integrated_grid.py
python tests/validate_mixed_paths.py
python examples/planner/path_matrix.py --output build/paths-v222.csv
python examples/planner/price_controls.py --output build/controls-v222.csv
python examples/planner/acceptance_grid.py --workers 4 --baseline docs/data/b200-v215.csv --output build/b200-v222.csv
python examples/planner/acceptance_grid.py --refined --workers 4 --baseline docs/data/b200-refined-v215.csv --output build/b200-refined-v222.csv
```

版本条目中的示例均为解析假设。独立 `theory` 报告保持原有语义，额外模拟时间通过有明确工作归属的 `integrated` 或 `experiment` 配置进入主预测。不能将独立实验总耗时直接加到已计费的算子上。

## v2.15.1 · 区分启用、执行、收费和核验

保留 `required`，在 `certify.evidence` 传入如 `[{"capability":"launch","level":"charged","request":"one"}]`。需开启 ledger 和追踪，建议使用 contract。按已提交批次、阶段、种子、Worker 和请求过滤正工作量，observed 包括影子事件，checked 另要求整条路径契约通过。缺少证据保守拒绝，批内共享耗时不逐请求累加。

## v2.15.2 · 修复 Agent 的输入绑定

Agent 按生成的副本、循环和模板 ID 绑定辅助输入，只有提交的批次写入 `metrics.inputs.events`。首图插入行数按合并后的二维块向上取整，LoRA 使用每轮实际 query 行。

## v2.15.3 · 消除 LoRA 静默误配

旧版 `adapters[].requests` 按输入顺序分配互不重叠的请求，余下请求使用基座。多个适配器缺少计数时需逐请求指定 adapter。每组增量 FLOPs 为 2 × 实际行数 × rank × (输入维度 + 输出维度) × 副本数。

## v2.15.4 · 补齐投机和开放 PD 的能力证据

从各运行种子的验证路径统计验证行、接受与丢弃数。开放 PD 在返回前保存各跳传输字节。实际发生非零工作后才补充 `speculation` 与 `paths` 能力，供认证搜索筛选。

## v2.15.5 · 修复外部租约的峰值复算

外部租约在 [start, end + delay) 内占用地址。峰值复算将租约 extent 拆为 live 与 holes 加入原有分项，保留独立诊断字段，避免总量重复相加。

## v2.15.6 · 禁止未执行的资源约束被当作已满足

直接调用可检查 `pricing.uncovered`。认证搜索自动排除缺少执行时钟的外部预留和租约候选。一般路径不要求无通信的请求产生网络字节，必须走指定链路时使用 paths 证据。

## v2.16.0 · 统一动态输出路径

动态 `experiment.output_path` 降为 Host 输入队列、同步采样、反分词与分包服务。每 Token 服务时间为 10⁶ / TPS 微秒，往返网络延迟均分，线速从 GB/s 换成 Mbps。与显式 host 重复声明时拒绝。

## v2.16.1 · 动态分配与释放

动态 lifetime 默认按轮复用工作区，按 stage 和 storage 合并重叠分配。指定 `axis="clock"` 时映射为物理时间租约并启用时间线。默认对齐 256 B，释放边界取取消与完成的较早者再加 delay_ms。不允许多个分配器重复声明。

## v2.16.2 · 动态格式与精度转换

静态与动态共用 transport 公式。逐张量分开 payload、scale、zero 和对齐，源与目的耗时各取访存、转换二者的最大值，中间加线上传输。相同格式转换为零，显式搬运仍产生字节。默认按无历史首块计费，per_token 按 Decode 行，常驻目标与临时线格式分别进入显存。

## v2.16.3 · 访存轨迹进入动态缓存

动态 locality 将每轮附加访存链作为独立依赖。按 Worker 和 EP Rank 复制 LRU 状态，选中后提交。默认写穿，writeback=True 时脏对象被驱逐才写回。IO 时间取 HBM 与 L2 两者最大值，双缓冲只隐藏非首尾重叠。

## v2.17.0 · 统一微批和阶段计划

动态 `pipeline.batches=[1,2]` 定义按提交次数循环的微批人数上限。流式按副本推进，PD 的 P 与 D 分别计数。允许到达不足的尾批，原槽位上限仍有效，禁止同一计划再给出独立 streaming 控制。

## v2.17.1 · 让自定义图进入在途流水

显式时长的阶段 DAG 在每轮按 prefill、decode 或 mixed 分派，指定同一合法 PP stage。依赖、流顺序与共享负载决定关键路径，作为前置 Kernel 进入流水。引用已有 operator 的替换图继续由原执行器处理。

## v2.17.2 · 动态显式网络流

动态 network.flows 按阶段注入额外传输。arrival_ms 相对批次起点，依赖完成与到达取晚。单流耗时为字节 / (10⁶ × 最窄链路 GB/s)，同向链路按负载竞争，各跳独立累计字节。流 ID 必须唯一，跨轮并发由执行引擎另行处理。

## v2.17.3 · 跨池统一资源时间线

为 PD、前缀池与 Agent 增加物理卡起始编号，P 在前，独立 D 在后，共池复用编号。按外部预留窗口边界分段，组内最窄可用份额限制执行速度，容量不足等待冲突租约释放。SM 与 HBM 的外部窗口按卡组取保守上界。dma/N 和 nic/N 按物理卡 N 的传输端点限制可用带宽，fabric 限制池间链路，path/链路名可竞争同一跳。Draft、缓存和迁移流只共享显式映射到同一资源的部分。

## v2.18.0 · 开放流量视觉输入

普通与分离开放流量先用种子生成配对到达，再按租户绑定图像。vision 可作为默认配置，tenants 下的同名字段覆盖默认值。编码依赖和插入行进入请求的实际首轮，未调度请求不产生编码事件。

## v2.18.1 · 开放流量多 LoRA

开放流量按租户与 adapter ID 共同划分权重身份。tenants 可指定适配器，cold=True 按缺页权重 / 有效带宽计算装载。活动权重受保护，adapter_capacity_bytes 限制每个 Worker 的驻留集合，超限时先驱逐最久未用项。

## v2.18.2 · 多轮资产继承与隔离

DAG 的默认图片只绑定根节点。历史图片随父上下文继承，新图显式传入 vision。按命名空间、资产 ID、适配器及图像参数分配不与文本冲突的占位符。同一 Worker 复用已编码资产，跨域父子仍拒绝。

## v2.18.3 · 重审原 50 格及替代接口

原样复跑 `examples/planner/path_matrix.py`，从 paths-v215.csv 提取的 50 格全部 checked。全矩阵 376 格通过契约、8 格为历史 API 对照。输出 -resolved.csv 保留旧拒绝原因及新指标。逐格注入非法输入，并联合检查七类配置。

## v2.19.0 · 请求级 KV 与状态缓存

跨轮缓存按请求历史长度比例分配逻辑 KV 字节，稳定排序后用累计取整差守恒，固定大小的状态仍按请求分配。transactions.history_page_bytes 开启分页，sets 和 ways 控制对象组相联，CRC32 决定组号。未给出物理地址时这是一种冲突假设。

## v2.19.1 · 逐秩稀疏与分页访问

access.rank_pages 按页号模分片数分配 KV，逐秩计算 sector 对齐后的事务字节，慢秩与已计随机访存下界取最大。DSA 可传有序 selected_positions，历史中可用位置不足时保留原解析布局。同步兼容历史矩阵读取和列表式静态投机报告。

## v2.19.2 · 用最终代价复选融合和 Tile

fusion.replay_top=K 时按动态规划筛出 K 条不同发射方案，从相同缓存和张量状态重放访存、子步骤、流水、资源仲裁与账本，再提交最短方案。报告复选次序、节省量及是否穷举。目标为阶段内部服务时间，整机通信和后续队列仍由 Planner 计算，未遍历的方案没有误差上界。

## v2.20.0 · 统一混合层内部依赖

operators.hybrid 开启 MLA、树验证、门控、索引与归约分解。QK 与 PV 依维度拆分，树模型区分实际与填充对数。dependency_ns 逐条串行依赖计同步，SFU 与三角求解沿用独立吞吐。子步骤替换原计算项，保留发射次数和已有硬件下界。

## v2.20.1 · 跨轮 MoE 与投机联合路由

routing.request_routes 以请求 ID 绑定每个位置的专家偏好序列。编译缓存键包含来源、历史位置和验证节点，按层记录各分块的 request_nodes。所有已验证行参与分派、容量和跨 EP 字节计算，丢弃或回滚不退还计算，后续历史由实际提交长度决定。

## v2.20.2 · 真实完成时刻驱动释放

arena.retire_us 在真实批次完成后继续保留本轮附加工作区地址，按 Worker、阶段维护释放栅栏。尚未释放的跨度与外部租约共同参与碎片和容量准入，等待最近释放点后重试。排除已计入的外部租约和持久 Graph 池，迁移源页沿用 DMA 完成事件。

## v2.21.0 · 滚动预测复核完整动作序列

control.sequences=True 将角色或 P/D 数量与 Chunk 的组合在每个未来窗口做笛卡尔积，用相同因果预测和独立事件时钟回放完整序列，执行第一个动作后滚动重算。超出 max_sequences 明确拒绝，check_all 可核对短名单在当前动作域内的差距。

## v2.21.1 · 统一候选和有效吞吐分母

搜索目标 good_token_throughput 令 certify、capacity、frontier 和 refinement 共享逐种子候选记录及最差达标 Token/s 排序。流量按窗口内达标 Token 计，缺少逐 Token 时钟的任务按完成时刻计最终输出。成本与能耗保留到排空的卡时积分，缺失费率保持未知。

## v2.21.2 · 可持续 QPS 与尾部边界

certify.stability.windows_ms 让每个候选按相同种子重放多个观察窗，同时检查积压斜率、P95/P99 和原有成功率。min_tail 默认 100，样本不足保留未决。qps_grid 给出有限搜索网格上的可行最高值和含未决点的上界，不外推长期稳定性。

## v2.22.0 · 冻结第二轮端到端基线

### 单卡 B200 的并发边界

使用 Qwen3.8-27B 和 BF16 KV，每个请求输入 8192、输出 1024。并发从 1 到 32，每档运行 10 倍并发数的请求。Prefill 分块上限 8192，每轮总预算 16384。所有请求的 TTFT 不超过 2000 ms、每请求平均 TPOT 不超过 30 ms 才通过。单次最大 Token 间隔另列在 CSV 的 `max_itl_ms`，不参与这两个门槛。

每套结果独立重算 128 个点、21120 个请求和 21605760 个相邻 Token 间隔。在每个模式与精度分组中，最大达标并发也取得最高达标输出吞吐。下表使用该档最慢请求的 TTFT 和 TPOT，两个最大值可以来自不同请求。

|策略|硬件模型|精度|最大并发|TTFT ms|TPOT ms|输入 Token/s|输出 Token/s|
|---|---|---|---:|---:|---:|---:|---:|
|自动计价|硬件感知|BF16|7|1828.274|9.112|5981.124|747.641|
|自动计价|硬件感知|NVFP4|15|1966.626|5.450|21518.308|2689.788|
|自动计价|理想上界|BF16|9|1813.734|9.260|7625.117|953.140|
|自动计价|理想上界|NVFP4|28|1950.975|6.943|31958.953|3994.869|
|算子与 Tile|硬件感知|BF16|5|1694.326|8.683|4439.262|554.908|
|算子与 Tile|硬件感知|NVFP4|14|1917.218|5.277|20702.295|2587.787|
|算子与 Tile|理想上界|BF16|9|1849.591|9.291|7596.970|949.621|
|算子与 Tile|理想上界|NVFP4|27|1985.736|6.860|31166.395|3895.799|

在硬件感知模式下，加入算子子步骤与有限缓冲的 Tile 流水后，BF16 的最大达标并发从 7 降到 5，NVFP4 从 15 降到 14。两组策略都在相同的模型和流量上重放。各自与上一版同配置的 128 行完全相同，复用[自动计价 CSV](data/b200-v215.csv)和[精细计价 CSV](data/b200-refined-v215.csv)。[重算清单](data/grid-v222.json)保存新输出的 SHA-256、逐项最大差和准入变更数。

为什么再加一个并发会失败？精细硬件感知下，BF16 并发 6 的 TTFT 升至 2035.487 ms，TPOT 仍为 9.129 ms。NVFP4 并发 15 的 TTFT 升至 2052.328 ms，TPOT 仍为 5.528 ms。两者在下一档都触发 `base/max_ttft_ms`，即使提高 TPOT 上限也不能让这两个候选通过。

这项回归检验已有参数的兼容性。它只启用了该工作负载需要的机制，例如它没有图像、专家或外部传输，不能单独用来证明那些路径生效。对应的提交事件见本页顶部的 50 组逐项记录。全部数字来自理论仿真，未使用实机拟合。

### 其他验收

- 384 组保留原参数，376 组通过契约，8 组沿用旧 API。原 50 组均有对应拒绝反例。
- 31 个正向扰动与 31 个负向对照均符合预期。
- 320 组组合测试中，252 组可行，68 组按预期拒绝。120 组混合测试中，110 组可行，10 组按预期拒绝。拒绝项属于独立的非法或不可行配置，不在原 50 组内。


## v2.22.1 · 精细模型参与度登记

新增 pricing.participation，逐项记录启用、调度、观测、收费、端到端生效和未覆盖原因。旧 metrics 和 API 不变。


## v2.22.2 · 统一静态与动态关键路径时钟

新增统一 Critical Path 账本，静态、连续批处理、开放流量、PD 和 Agent 都输出归一化事件跨度。兼容旧指标，未替换既有调度器。


## v2.22.3 · 端到端因果归因

新增 attribution 账本，将可见 TTFT、TPOT、吞吐、队列和容量结果映射到已提交证据、关键跨度和资源工作量。


## v2.22.4 · 动态硬件运行因子

增加占用率、频率、HBM 和标量路径的纯理论运行因子摘要，并写入 pricing.hardware_runtime。未传运行因子时保持原有峰值模型。


## v2.22.5 · 全局资源仲裁账本

增加统一资源窗口与已提交事件的重叠计算，报告 SM、HBM、DMA、NIC 和链路保留工作量。未映射资源仍保留 uncovered 诊断。


## v2.22.6 · CUDA Graph 生命周期

增加 Capture、Replay、Shape Hit、Eager Fallback 和命中率的统一理论账本。


## v2.22.7 · 全局 Fusion 候选搜索

增加有界全局融合候选、穷举标志和局部最优界限报告。


## v2.22.8 · 模型到 Kernel Lowering

根据 layer_types 生成可追踪的算子和 Kernel 注册表，标记未解析层。


## v2.22.9 · 统一并行布局搜索

增加 TP、PP、DP、EP、CP 的统一理论布局候选和库存裁剪。


## v2.23.0 · 物理 Collective 计价

增加 Ring 和 Tree 集体通信的消息量、跳数和带宽理论计价。


## v2.23.1 · Cache 读取与预取流水

增加 Prefix Cache 回读、预取和重计算的端到端决策摘要。


## v2.23.2 · Agent 工具闭环摘要

增加并行工具层级、失败率、重试和有效 Token 的理论端到端摘要。


## v2.23.3 · 鲁棒 SLO 边界

增加有限样本的上下界、均值和置信度记录，不把有限窗口当作无限稳定性证明。


## v2.23.4 · 全局 Pareto 搜索

增加 TTFT、TPOT、成本等多目标候选的非支配集计算。


## v2.23.5 · 约束冲突解释

增加 Planner 失败原因去重和最小冲突集合输出。


## v2.23.6 · 理论校准接口

增加独立的理论值误差区间接口，校准数据不会静默覆盖纯理论结果。


## v2.23.7 · 覆盖度与可信度报告

增加启用、调度、收费和端到端覆盖度汇总。


## v2.23.8 · 统一架构参与度冻结

将参与度、统一时钟、因果归因、硬件运行、资源仲裁、覆盖度和纯理论声明统一挂到 pricing 结果，冻结 API 兼容性和未参与模型清单。

## v2.23.8 使用参与度和精细模型注册表

每个开启 `integrated` 的结果都增加 `pricing.participation`、`pricing.coverage`、`pricing.attribution`、`pricing.fine_models` 和 `pricing.freeze`。这些字段是新增字段，旧的 TTFT、TPOT、吞吐、显存和报告字段保持不变。

```python
x = s.predict(model, integrated=dict(
    operators=dict(hybrid=True),
    buffering=dict(staged=True),
    contract=True,
))
p = x.pricing
print(p["participation"]["models"])
print(p["coverage"])
print(p["attribution"]["critical_spans"])
print(p["freeze"]["inactive"])
```

参与度状态含义如下。

| 状态 | 含义 |
|---|---|
| `enabled` | 配置中开启 |
| `scheduled` | 已进入执行计划 |
| `observed` | 产生了可观察事件 |
| `charged` | 事件进入收费账本 |
| `end_to_end` | 具备进入请求时钟或容量路径的证据 |
| `inactive` | 开启但没有匹配到有效工作 |

`fine_models` 记录 CUDA Graph、模型到 Kernel Lowering、并行布局、Cache 和 Agent 的适用摘要。它不会把独立 `theory` 报告自动冒充为已收费的端到端时间。`freeze.strict_ready` 为假时，Planner 应先查看 `inactive` 和 `uncovered`。

所有这些结果仍然是纯理论计算。`validation.calibration.interval` 只返回单独的误差区间，不会覆盖理论值。


## v2.24.0 · 数值敏感性参与度

新增 planner.sensitivity 的 A/B 数值比较，逐字段记录 TTFT、TPOT、吞吐、总时长和显存变化，并将比较结果作为统一参与度证据。


## v2.24.1 · 严格未覆盖资源模式

新增 integrated.strict_uncovered。Timeline 中无法映射到 SM、HBM、DMA、NIC、Fabric 或已声明 Path 的资源会在严格模式下直接进入缺失证据并拒绝候选，默认模式保持兼容。


## v2.24.2 · 统一 Planner 证据接口

新增 planner.evidence_api，统一 normalize 和 require 接口，并让 certify 等搜索结果附带 evidence_contract。保留旧 evidence.missing、pricing.required 和旧搜索参数。

### 数值敏感性、严格资源和统一证据

对两个已经完成的理论预测做数值 A/B 比较。

```python
from ifsim.planner.sensitivity import compare
delta = compare(baseline, candidate)
assert delta["sensitive"]
print(delta["changed"])
```

严格检查资源映射时开启新字段。默认值保持兼容。

```python
x = s.predict(
    model,
    integrated=dict(
        timeline=dict(reservations=[
            dict(resource="sm/0", start_ms=0, end_ms=1)
        ]),
        strict_uncovered=True,
        contract=True,
    ),
)
```

`unknown/0`、未声明的 `path/*` 和非法物理资源会进入 `pricing.uncovered`，严格模式会拒绝该候选。所有 Planner 搜索结果都可以通过统一接口核验。

```python
from ifsim.planner.evidence_api import normalize, require
contract = normalize(x.pricing)
decision = require(x.pricing, [
    dict(capability="operators", level="checked")
])
```


## v2.24.3 · CUDA Graph 动态形状和统一提交时钟

增加 Graph Shape Hit、Eager Fallback、全局 Stream/DMA 调度、SM 抢占账本和 Tile 候选摘要，并将这些结果接入 pricing.resource_arbitration 与 pricing.fine_models。


## v2.24.4 · 全局 Stream 与 DMA 资源调度

补充 Compute、CUDA Stream、DMA Engine 和网络事件的统一排队与资源并集统计，保留优先级和队列等待证据。


## v2.24.5 · 抢占、取消与资源回收

增加 SM 抢占、暂停、Drain、请求取消和已完成工作保留模型，报告抢占增加时间、取消回收量和剩余工作。


## v2.24.6 · 全局 Fusion 与 Tile 搜索

增加 Fusion 与 Tile 的联合有界候选搜索、穷举标志和全局候选摘要，并接入 pricing.fine_models。


## v2.24.7 · 精细模型效果账本

新增 `pricing.fine_effects`，把 `lowering`、并行布局、Graph、Cache、Agent、抢占以及 Fusion/Tile 的精细理论结果统一成选中候选、理论时间、已收费证据和端到端状态。候选搜索本身不会被误记为运行时收费，只有已有提交时钟或资源证据时才标记为 `charged`。


## v2.24.8 · 逐 Kernel 归属

当请求提供 `_layers` 或逐层架构时，新增 `fine_models.kernel_attribution`，把已经提交的统一时钟跨度按理论注册表中的 Kernel 数量守恒分摊到层和算子。它会返回 `total_ms` 与 `conservation_error`，用于审计 lowering 是否覆盖整条时钟。


## v2.24.9 · 精细模型资源与容量影响

新增 `fine_models.resource_effects`，将精细模型的理论时间映射到已经提交的 SM、HBM、DMA、NIC 和路径资源账本，同时保留预留工作量和容量证据。它只分摊已有资源总量，不凭空增加硬件测量结果。


## v2.24.10 · 精细模型证据闭环

新增 `pricing.fine_contract`，逐个精细模型记录 `scheduled`、`charged`、`end_to_end`、未解析层和严格就绪状态。`strict_ready=False` 时，Planner 可以看到具体的 `model@resolved` 或 `model@end_to_end` 缺口，仍保留旧的 `pricing.evidence`、`missing` 和搜索 API。


## v2.24.11 · 显式精细模型计价

在 `integrated.sensitivity.fine_charge` 中显式指定模型、阶段和缩放系数后，统一 Planner 才会把选中理论开销加入 TTFT、TPOT 和输出吞吐。默认不计价，旧调用保持原数值。示例：

```python
x = predict(model, integrated=dict(
    sensitivity=dict(fine_charge=dict(
        apply=True, models=["fusion_global"], phase="split",
        prefill_fraction=0.5,
    )),
))
print(x.pricing["fine_charge"])
```


## v2.24.12 · 精细计价 SLO 投影

新增 `pricing.fine_projection`，同时保存未计价基线、精细计价后的 TTFT、TPOT、输出吞吐和总时长，并按 `target_ttft_ms`、`target_tpot_ms` 输出投影 SLO 结果。它只读取统一 Prediction 的结果，不引入实测数据。


## v2.24.13 · Cache 与 Agent 场景适配

Prefix Cache 现在从已提交的 `prefix_cache` 指标读取回读、卸载、预取和等待理论时间。Agent 现在从 `tool_stats` 与 Monte Carlo 任务摘要读取工具忙时、任务延迟、有效吞吐和成功率，再进入 `fine_effects` 与 `fine_charge`。


## v2.24.14 · 严格精细计价守卫

将 `fine_charge.require=True` 接入统一 Planner。指定模型没有精细效果证据，或当前结果不支持 TTFT/TPOT 投影时，Planner 会把 `fine_charge:<model>` 或 `fine_charge@prediction` 加入统一 `missing` 并拒绝候选。默认 `require=False` 保持兼容。


## v2.24.15 · 跨路径精细计价

统一 `fine_charge` 现在同时支持标量 Prediction、Continuous Batching、PD 和只提供 `metrics` 的 Traffic/OpenPD 结果。分布式路径保留 mean/max/P95/P99 的理论增量，并按已知总时长调整输出吞吐。没有可用指标时返回 `supported=False`，不会伪造时间。


## v2.24.16 · 精细搜索候选摘要

新增 `pricing.fine_search`，统一暴露精细计价后的 TTFT、TPOT、输出吞吐、SLO 状态和目标分数。容量、延迟和吞吐搜索可以读取同一摘要，默认未开启精细计价时仍保持原有排序。


## v2.24.17 · 精细计价敏感性

新增 `pricing.fine_sensitivity`，按 0.5、1.0、1.5 倍理论开销生成 TTFT、TPOT、吞吐和总开销行，并检查 TPOT 单调性。它为 Pareto 和鲁棒 SLO 搜索提供可复用的理论扫描，不改变默认候选排序。


## v2.24.18 · 精细模型统一证据出口

将 `fine_charge`、`fine_projection`、`fine_search`、`fine_sensitivity` 和 `fine_contract` 同步放入 `evidence_contract`，并在 `freeze` 中增加 `fine_strict_ready` 与 `fine_missing`。至此跨路径精细计价阶段的摘要、投影、搜索和严格拒绝使用同一证据出口。


## v2.24.19 · 统一总时长与成本计价

精细计价现在同步更新 Continuous、PD 等标量结果的 `elapsed_ms`，并按 Prefill/Decode 增量重新计算吞吐。容量和成本搜索因此读取同一套精细理论总时长，默认未启用精细计价时保持原数值。


## v2.24.20 · 精细 Pareto 前沿

统一 `pareto` 会优先读取候选 `pricing.fine_search` 中的 TTFT、TPOT、吞吐等指标。没有精细摘要的历史候选仍使用顶层字段，因此旧 Pareto 调用和结果格式保持兼容。


## v2.24.21 · 精细鲁棒 SLO

新增 `pricing.fine_robust`，对精细敏感性扫描计算 TTFT、TPOT 和吞吐的有限理论上下界、均值和置信度。它与现有 `robust.bounds` 共用公式，不把有限扫描解释为无限稳定性证明。


## v2.24.22 · 搜索与成本审计闭环

容量结果和成本候选现在同时附带 `fine_search`、`fine_robust`、`fine_charge` 和 `fine_contract`。因此 Pareto、容量、成本和鲁棒 SLO 搜索使用同一精细证据记录，旧字段继续保留。


## v2.24.23 · 鲁棒精细 SLO 约束

精细敏感性结果现在可以作为候选的理论准入条件。把 `robust` 放入 `integrated.sensitivity.fine_charge`，可声明 `confidence`、`max_ttft_ms`、`max_tpot_ms`、`min_output_tps` 和 `require=True`。Planner 使用有限敏感性网格的 `upper` 或 `lower` 边界判定候选，并把 `fine_robust:<limit>` 写入统一失败原因。未设置 `require` 时仍只记录证据，不改变旧搜索结果。

```python
integrated = dict(sensitivity=dict(fine_charge=dict(
    apply=True, models=["fusion_global"],
    robust=dict(require=True, confidence=0.95,
                max_ttft_ms=20, max_tpot_ms=2,
                min_output_tps=1000),
)))
```

这仍是有限理论网格上的鲁棒筛选，不代表无限随机过程或真实设备的统计保证。


## v2.24.24 · 精细 Frontier 延迟

`frontier` 现在读取 `pricing.fine_search.latency_ms`。静态候选使用精细 TTFT 与 TPOT 重新计算请求级端到端延迟，开放流量使用同一精细延迟摘要覆盖基础 P99。没有开启精细计价时沿用原有延迟和成本计算。


## v2.24.25 · 精细流量账本

Traffic、PD 和 OpenPD 的精细计价现在会同步平移逐请求 Token 时间，并更新可用的逐种子 `good`、成功率和有效 QPS。这样成本搜索、SLO 检查和单位成本分母不会继续读取未计价的旧请求轨迹。没有请求级时间戳时仍只更新已有指标摘要，不会伪造逐请求数据。


## v2.24.26 · 精细门控覆盖 Refinement 与 Frontier

`refinement` 和 `frontier` 现在也执行 `fine_robust.require=True` 的统一门控。粗筛阶段把违反精细鲁棒边界的候选降低优先级，精算阶段写入相同的 `fine_robust:<limit>` 原因。Frontier 的基准和情景表只保留通过精细门控的候选，避免精细证据只出现在结果字段而没有参与最终集合。


## v2.24.27 · 精细流量汇总一致性

开放流量的精细计价现在同步更新顶层 `latency_ms`、`max_gap_ms`、逐种子 `latency_ms` 和 `cost_per_good_request`。请求轨迹、种子运行记录和成本搜索读取同一套理论增量，旧结果在未开启 `fine_charge` 时保持不变。


## v2.24.28 · 精细成本证据

成本候选的 `fine_search` 摘要现在带有 `cost` 和 `cost_per_good`。单位成本来自统一 billing 账本，独立 Pareto 或审计工具读取精细成本时不会因摘要缺字段而回退为零或旧的未计价值。


## v2.24.29 · 精细证据启用守卫

成本只有在 `fine_search.enabled=True` 时才写入精细摘要。关闭 `fine_charge` 的旧候选仍保留普通成本字段，不会被误标为精细成本证据。


## v2.24.30 · 鲁棒配置校验

`fine_robust` 现在在计算前验证 `confidence`、TTFT/TPOT 上限和输出吞吐下限，非法值会沿用 Planner 的 `ValueError` 语义立即拒绝。合法约束继续只解释为有限敏感性网格的理论边界。


## v2.24.47 · 统一理论回归矩阵

Planner 结果新增 `pricing.regression` 和 `evidence_contract.regression`，用于跨静态、Replay、容量、Frontier 和 Billing 路径对齐 fits、TTFT、TPOT 与峰值显存。

## v2.24.46 · 端到端守恒合同

`pricing.conservation` 和统一证据契约记录请求数、时间线事件数及守恒状态，供回归矩阵和跨路径审计使用。

## v2.24.45 · 校准不确定性传播

`pricing.calibration_uncertainty` 记录校准因子的有限理论区间和置信度。它用于解释 SLO、吞吐、容量和成本结果的理论不确定性边界。

## v2.24.44 · 显存 allocator 碎片与临时峰值

`pricing.allocator` 记录理论峰值、碎片因子、工作区、Graph 池和最终预留显存。

## v2.24.43 · 成本口径合同

`pricing.cost_basis` 和 Billing 证据现在明确成本分母、窗口、排空和种子范围。

## v2.24.42 · 结构化鲁棒 SLO 失败证据

`pricing.robust_failures` 和统一证据契约现在保留结构化失败记录，包含场景、种子、约束、观测值和理论来源。旧的字符串失败原因继续保留。

## v2.24.41 · 统一 Pareto 指标注册表

Planner 结果新增 `pricing.pareto_contract`，统一记录 `good_qps`、延迟、成本和显存指标的方向，避免不同搜索入口使用相反排序语义。

## v2.24.40 · 统一 ClockContract

每个 Planner 结果新增 `pricing.clock_contract`，明确请求到达、准入、计算、传输、完成、排空和计费时钟的理论口径。

## v2.24.39 · 显存与网络校准参与端到端计算

校准接口现在会缩放理论峰值显存并重新判断 `fits`。当执行结果包含 `network_ms` 时，网络校准因子会进入 TTFT、TPOT 和输出吞吐，随后由统一成本和 Pareto 搜索消费。

## v2.24.38 · 纯理论模型校准接口

在 `integrated.sensitivity.fine_charge.calibration` 中可声明 `runtime_factor`、`memory_factor`、`network_factor`、`source` 和 `confidence`。当前运行时因子会直接缩放精细 Prefill/Decode 理论开销，因此会同步影响事件重放、鲁棒 SLO、容量和成本 Pareto。校准只改变理论参数，不表示真实 GPU 测量，结果中的 `pricing.calibration` 和 `evidence_contract.calibration` 保留校准来源。

```python
integrated = {"sensitivity": {"fine_charge": {
    "apply": True,
    "event_replay": True,
    "models": ["fusion_global"],
    "calibration": {
        "runtime_factor": 1.15,
        "memory_factor": 1.05,
        "network_factor": 1.0,
        "source": "offline_theory_fit",
        "confidence": 0.9,
    },
}}}
```

## v2.24.37 · 跨场景鲁棒门控修复

容量 Pareto 的 `capacity` 轴现在映射到有效 QPS，不再访问不存在的字段。跨场景证据契约新增 `failures`，按场景记录精细鲁棒 SLO 失败原因，便于统一 Planner 在最终集合筛选时使用。

## v2.24.36 · 容量与成本 Pareto 联合搜索

容量搜索的 `capacity` 配置现在支持 `pareto=True` 和 `pareto_metrics`。默认同时最大化 `good_qps`、最小化 `cost_per_good`，并沿用精细鲁棒 SLO 门控。开放流量的训练种子和 holdout 种子都会先经过同一门控，失败候选不会进入 Pareto 集合。

## v2.24.35 · 跨场景证据聚合与鲁棒成本 Pareto

统一 `evidence_api.aggregate` 汇总各场景的事件重放状态、鲁棒 SLO 违规和精细单位成本。Certification 的 `certificate.evidence_contract.aggregate`、Frontier 报告和 Billing 候选都保留这一聚合结果，鲁棒门控失败会继续沿用 `fine_robust:<limit>` 语义。

## v2.24.34 · Frontier 与 Billing 证据消费

鲁棒 Frontier 现在优先使用事件重放后的精细成本，并把 `evidence_contract`、`fine_event_replay` 和 `fine_robust` 写入每个情景报告。统一 Billing 候选也保留同一份证据契约，避免成本搜索重新计算后丢失事件重放来源。

## v2.24.33 · 多场景鲁棒 SLO、容量搜索与事件证据闭环

事件级重放现在会随每个 certification 场景进入 `record.evidence_contract`，记录场景列表、事件重放场景、`fine_robust`、`fine_search` 和重放摘要。容量搜索也会在 `metrics.capacity` 中同步保存 `evidence_contract`、`fine_robust` 和 `event_replay`，因此容量、成本和多场景 Pareto 结果引用同一份精细证据。该字段是追加字段，旧的 `certificate`、`capacity` 和 `pricing` 字段保持不变。

## v2.24.32 · 事件重放多候选成本与 Pareto 联合搜索

开放流量搜索现在支持 `pareto=True` 和可选的 `pareto_metrics`。每个网格候选都会先完成事件级理论重放，再用重放后的有效 QPS、P99 延迟和单位达标成本进行联合非支配筛选。默认目标轴为 `good_qps`、`latency_p99_ms` 和 `cost_per_good_request`，吞吐类指标取最大值，延迟与成本取最小值。

```python
rows = search(
    model, 1,
    traffic=traffic,
    integrated={
        "fusion": {"replay_top": 1},
        "sensitivity": {"fine_charge": {
            "apply": True,
            "event_replay": True,
            "models": ["fusion_global"],
            "phase": "split",
        }},
    },
    objective="cost",
    pareto=True,
    pareto_metrics=("good_qps", "latency_p99_ms", "cost_per_good_request"),
    qps_values=(10, 20, 40),
    batches=(1, 2, 4),
)
```

候选的 `pricing.fine_search` 会同步写入重放后的成本和 P99 延迟。`pricing.fine_search.dynamic_cost` 保存候选总数、排序位置和全部候选成本，`pricing.fine_multi_search` 保存联合搜索的目标轴、非支配候选数量、事件重放标记和成本候选表。Pareto 默认轴包含成本，因此需要在 `TrafficConfig` 中提供 `gpu_hourly`。未开启 `pareto` 时仍按原有单目标排序返回全部可行候选，旧调用结果格式保持兼容。

## v2.24.31 · 开放流量事件级精细重放

在 `integrated.sensitivity.fine_charge` 中设置 `event_replay=True` 后，开放流量会先得到基线精细开销，再用 Prefill/Decode 理论增量重新驱动 Replay 事件循环。新增开销会进入轮完成时刻，后续到达会重新排队、超时、扩缩容和补位，最终更新逐请求记录、逐种子 QPS、队列和成本。默认关闭，旧 API 与旧结果保持不变。

```python
integrated = dict(
    fusion=dict(replay_top=1),
    sensitivity=dict(fine_charge=dict(
        apply=True, event_replay=True,
        models=["fusion_global"], phase="split",
    )),
)
```

结果中的 `pricing.fine_event_replay` 保存基线和重放后的总时长、有效 QPS 及理论增量。重放结果已经把精细开销写入事件时钟，因此 `fine_projection` 与敏感性表不会再次叠加同一笔开销。该重放仍使用确定性的理论事件模型，不代表真实 GPU 调度测量。
