# 端到端验收

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

新版的 384 组执行矩阵与 50 组受限配置复核见[统一执行与搜索](execution-search.md)。本页保留 v2.15.0 的历史数据。

## v2.15.0 冻结跨路径契约和兼容基线

在单卡 B200、Qwen3.8-27B、8192 输入和 1024 输出的固定闭环负载下，若每个请求的 TTFT 不超过 2 秒、逐请求平均 TPOT 不超过 30 ms，默认精细计价（`integrated=True`）在硬件感知模式下给出的 BF16 与 NVFP4 最大通过并发分别是 **7 和 15**。继续启用算子分解和 Tile 分段流水后，两组最大并发分别变为 **5 和 14**。若还要求每个相邻 Token 间隔不超过 30 ms，以上四个结果都降至 **2**。结果仅覆盖本页固定调度和有限网格。

### 一套工作量，两种时延门槛

每个候选有 `10 × C` 个请求，同时在途最多 `C` 个，完成即补位。每次请求生成 1024 个 Token，只形成 1023 个相邻间隔。对请求 `i`，到达时刻为 `a_i`，客户端看到的各个 Token 时刻为 `t_i,j`，单位为 ms。

```text
TTFT_i = t_i,1 − a_i
TPOT_i = (t_i,1024 − t_i,1) / 1023
最坏间隔 = max_{i, j>1}(t_i,j − t_i,j−1)
输出吞吐 = 1000 × Σ_i O_i / (最后一次完成 − 首次到达)
输入吞吐 = 1000 × Σ_i I_i / (最后一次完成 − 首次到达)
```

首 Token 由 Prefill 发出。平均 TPOT 门槛对 `max_i TPOT_i` 生效。逐 Token 门槛还会检查单次长停顿。以 BF16 硬件感知并发 7 为例，70 个请求一共给出 71,610 个间隔。第 1026 轮把 5 行 Decode 和 16,379 行 Prefill 放在一起，整轮 521.674 ms。最慢请求的平均 TPOT 只有 9.112 ms。两种上限回答了不同的服务问题。

<section class="slo-lab" aria-label="B200 计价、硬件模型与时延上限" data-grid='V215_DATA'>
<div class="slo-controls audit-models">
<label>计算模型<select id="slo-mode"><option value="hardware_aware">硬件感知</option><option value="ideal">理想上界</option></select></label>
<label>计价范围<select id="slo-policy"><option value="">默认自动</option><option value="refined_">细分算子及分段流水</option></select></label>
<label>间隔判定<select id="slo-latency"><option value="tpot">最慢请求平均 TPOT</option><option value="itl">最慢单次 ITL</option></select></label>
</div>
<div class="slo-controls">
<label>TTFT 上限 (ms)<input type="number" id="slo-first" min="0" step="any" value="2000"></label>
<label>间隔上限 (ms)<input type="number" id="slo-next" min="0" step="any" value="30"></label>
<label>纵轴<select id="slo-axis"><option value="output">输出 Token/s</option><option value="input">输入 Token/s</option><option value="ttft">最大 TTFT (ms)</option><option value="tpot">最大 TPOT (ms)</option><option value="itl">最大 ITL (ms)</option><option value="peak">显存峰值 (GiB)</option></select></label>
<button id="slo-reset" type="button">重置</button>
</div>
<div class="slo-best" aria-live="polite"><div class="slo-bf16"></div><div class="slo-nvfp4"></div></div>
<svg viewBox="0 0 720 295" role="img" aria-label="横轴为并发请求数的理论性能曲线"></svg>
<div class="slo-caption">实心点表示达标，空心点表示超限。选择纵轴后点击曲线或拖动滑块查看单档数据。</div>
<label for="slo-index">查看并发 <strong id="slo-number"></strong> <span id="slo-count"></span></label>
<input type="range" min="1" max="32" step="1" value="7" id="slo-index">
<div class="slo-detail" aria-live="polite"><div class="slo-bf16"></div><div class="slo-nvfp4"></div></div>
</section>
<script defer src="../b200-slo.js"></script>

工作负载固定为 BF16 KV、`prefill_chunk_size=8192`、`max_num_batched_tokens=16384`。每个精度分别跑 `ideal` 和 `hardware_aware` 两种模式，逐一搜索并发 1 至 32。下表采用默认自动计价，列出平均 TPOT 门槛下**最高通过并发**对应的结果。输入、输出吞吐单位均为 Token/s，各时延单位均为 ms。

|硬件模型|权重配置|并发|最大 TTFT|最大 TPOT|最大 ITL|输入吞吐|输出吞吐|峰值 GiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|硬件感知|BF16|7|1828.274|9.112|521.674|5981.12|747.64|58.80|
|硬件感知|NVFP4|15|1966.626|5.450|262.536|21518.31|2689.79|30.15|
|理想上界|BF16|9|1813.734|9.260|403.117|7625.12|953.14|60.21|
|理想上界|NVFP4|28|1950.975|6.943|140.110|31958.95|3994.87|39.33|

图表按已有点重新筛选。改变时延上限不会重排队列。`max_tpot_ms` 和 `certify.max_itl_ms` 属于结果约束。要让设备主动缩小 Prefill 分块，需要另设 `target_tpot_ms` 和 `target_ttft_ms`，再跑 [动态调度](decisions.md)。最大可行并发和最高吞吐需要分别求最大值，不能假设同一档一定同时获得两者。

本次全量复算共 128 个点、21,120 个请求和 21,605,760 个相邻间隔。在同样的 `integrated=True` 配置下，TTFT、TPOT、输入吞吐、输出吞吐和显存峰值与旧版在保存的八位小数精度内一致，准入判定变更 0 项。四个分组的最大通过并发也恰好是最高通过吞吐所在档。旧表没有保存逐点 ITL，新增列只报告新运行的直接观测。下载 [v2.8.28 基线](data/b200-v2828.csv) 与 [v2.15.0 完整网格](data/b200-v215.csv)。

### 细分算子和分段流水如何改变准入

在图中切换「计价范围」，保持模型、精度、请求序列、硬件模型与 SLO 不变。第二轮网格在默认计价基础上启用 [算子内部步骤](operator-ledger.md) 和 [Tile 分段流水](kernel-choice.md)。下面的调用只复算一个候选。`required` 让 Planner 对缺少计价证据的候选明确报错或拒绝。

```python
import ifsim as s
from examples.planner.integrated import b200, WORKLOAD, LIMITS

log = []
rows = s.search(
    b200(), 1, device=s.DEVICES["b200"], **WORKLOAD, **LIMITS,
    batches=[6], objective="throughput", performance_model="hardware_aware",
    integrated=dict(operators=True, buffering=dict(staged=True)),
    certify=dict(plans=[{}], multiple=10, keep=1, log=log,
                 required=["operators", "staged"], variants={"bf16": dict(quant="bf16")}),
)
print(log[0]["pricing"]["base"]["applied"])
print(log[0]["cases"]["base"][0]["ttft_ms"], log[0]["reasons"])
assert not rows and "base/max_ttft_ms" in log[0]["reasons"]
```

[第二套 128 点数据](data/b200-refined-v215.csv)逐点保存 `applied`。按同一并发档复核时，硬件感知 BF16 在并发 6 的最大 TTFT 为 **2035.487 ms**，NVFP4 在并发 15 为 **2052.328 ms**，两者均超过 2 秒。此时最大 TPOT 分别只有 9.129 和 5.528 ms。丢失这两档的直接原因是首 Token 超时。可下载[六点独立复核表](data/boundary-v215.csv)与全网格逐列比较。

|硬件模型|权重配置|并发|最大 TTFT|最大 TPOT|最大 ITL|输入吞吐|输出吞吐|峰值 GiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|硬件感知|BF16|5|1694.326|8.683|676.046|4439.26|554.91|57.38|
|硬件感知|NVFP4|14|1917.218|5.277|273.814|20702.30|2587.79|29.44|
|理想上界|BF16|9|1849.591|9.291|411.077|7596.97|949.62|60.21|
|理想上界|NVFP4|27|1985.736|6.860|147.964|31166.40|3895.80|38.62|

两种精度、两种硬件模型各跑 32 个点，额外复算 21,120 次请求。与默认网格逐档相比，128 点的 TTFT 均变长、输出吞吐均下降，峰值显存未变。**4 个候选从达标变成超限**，分别为硬件感知 BF16 的并发 6、7，硬件感知 NVFP4 的并发 15，以及理想模式 NVFP4 的并发 28。它们都越过了 TTFT 门槛。例如理想 NVFP4 的并发 27 为 1985.736 ms，28 为 2062.985 ms。每组最高达标并发也是最高达标输出所在档。加上单次 ITL 门槛后，四组都只剩并发 1 和 2。

在硬件感知模式下，输出吞吐变化可以拆成两项。用 `R₀(C)` 表示默认吞吐，`R₁(C)` 表示新吞吐，`C₀`、`C₁` 分别为两次达标的最大并发。先固定并发改变价格，再沿新曲线移到达标并发。单位为 Token/s。

```text
R₁(C₁) − R₀(C₀) = [R₁(C₀) − R₀(C₀)] + [R₁(C₁) − R₁(C₀)]
```

|精度|并发 C₀ → C₁|原达标吞吐|原并发重新计价，已超限|新达标吞吐|同并发变化|调整并发的变化|总变化|
|---|---:|---:|---:|---:|---:|---:|---:|
|BF16|7 → 5|747.64|706.85|554.91|−40.79|−151.94|−25.78%|
|NVFP4|15 → 14|2689.79|2649.75|2587.79|−40.04|−61.96|−3.79%|

例如 BF16 在同一并发的输出吞吐仅下降 5.46%，原来的并发 7 已不满足 TTFT。把并发下调至 5 后，两项一起使达标吞吐下降 25.78%。这些数值只反映两种理论假设对部署选择的影响。

#### 先从单个请求定位差异

[单请求分步对照](data/single-v215.csv)采用硬件感知静态预测，打开 `contract=True` 复核时钟和显存。每行保留上行的全部成本，同一精度内逐项启用。最后一步同时加入张量依赖、细粒度访问和融合联合选型，只在本例中测试。上面的第二套容量网格使用第三行的组合。

|一次增加的配置|BF16 TTFT ms|NVFP4 TTFT ms|BF16 TPOT ms|NVFP4 TPOT ms|
|---|---:|---:|---:|---:|
|默认自动|260.797|130.564|6.892471|2.017069|
|`operators=True`|265.078|134.845|6.892471|2.017069|
|`buffering.staged=True`|338.958|136.419|6.897284|2.018267|
|`tensors=True`、`access=True`、`fusion.joint=True`|338.301|136.419|6.895722|2.016964|

BF16 拆开算子后首 Token 增加 4.281 ms，再将 Tile 搬运、发射与消费按依赖排队后增加 73.879 ms。相同两步在 NVFP4 上分别增加 4.281 和 1.574 ms。联合选型能够换掉局部更慢的候选，增加分析细节后总时间可以下降。这里用中点估算 Decode，单请求输出吞吐按 `1024000 / (TTFT + 1023 × TPOT)` 计算。多请求表用逐轮调度，不能把单请求结果乘以并发。

#### 为什么 9.112 ms 的平均 TPOT 仍有半秒停顿

回到默认硬件感知 BF16 并发 7。[第 1026 轮明细](data/gap-v215.json)显示，请求 7 的第一个 Token 于 9848.890 ms 送达，第二个于 10370.564 ms 送达。期间 5 个 Decode 行与两个新请求的 8192 行、8187 行共用 16,384 行预算。仅 `gate_up` 和 `down` 两项投影就用去 228.402 和 110.939 ms，合计占这一轮约 65%。逐项相加可还原 521.674 ms。将它摊到 1023 个间隔，对该请求平均 TPOT 的直接贡献约 0.510 ms。交互图可切换到最大 ITL 查看这类停顿。


### 同一输入在两版中的判定差异

以下是用原审查用例在当前版本复算的结果。主网格的默认计价保持稳定，带有特定约束的其他用例仍可能发生变化。测试细节见[部署决策与准入](decisions.md)。

|反例与输入条件|v2.8.28|v2.15.0|
|---|---|---|
|开放流量外层 TTFT 或 TPOT 上限为 0.01 ms，候选把局部目标改为 5 ms 或清空|四种覆盖都被接受|四种覆盖都被拒绝|
|容量只多留 1 KiB，`experiment.lifetime` 追加 4 KiB|超限 3072 B 仍入选|与 `arena` 一致，超限 3072 B 被拒绝|
|SMEM 上限 12 KiB，六个 Tile 中有一个可用|全候选被拒绝，单测合法项能通过|回退到合法的 16 × 64 × 32|
|EP2、Grouped MoE、1 或 2 个分块|Prefill 与 Decode 汇总有 33,280 和 2,080 B，逐核均为 0|两个阶段逐核求和分别等于 33,280 和 2,080 B|
|CP2、90% 算力和带宽预留、允许 Ring 重叠|隐藏通信 0.114 μs，沿用零预留窗口|实际 Attention 为 2.280 μs，可隐藏 1.140 μs|
|不排空 PP1，A 最长间隔与 B 的 TTFT|49.614 / 56.241 ms|9.999 / 63.499 ms|
|不排空 PP2，A 最长间隔与 B 的 TTFT|49.559 / 52.671 ms|9.999 / 59.804 ms|

最后两行的 A 请求为 16 → 6，B 在 0.1 ms 到达，请求为 2048 → 2，分块上限 2048，整轮预算 4096。两版均只设 `target_tpot_ms=10`。延后 B 的部分 Prefill 可以减少 A 的停顿，代价是 B 的 TTFT 增长。关闭这一目标后，新版的两组间隔回到 49.614 和 49.559 ms。这个小例与前面的固定分块容量搜索分别计量。

### 八条执行路径的对照

按下面的选择框查看同一个开关在八条路径上的表现。表中时延单位为 ms，输出单位为 Token/s，显存单位为 GiB。动态请求取最慢请求的 TTFT 与平均 TPOT。开放服务使用观测窗口计算吞吐，Agent 本栏是模型请求吞吐，任务级成功率和工具成本另见 [服务路径](service-paths.md)。

<section class="slo-lab ifsim-paths" aria-label="八条执行路径结果对照" data-rows='V215_PATHS' data-settings='V215_SETTINGS'>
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

用两层小模型隔离机制的影响，隐藏维 128，8 个 Q 头和 2 个 KV 头，头维 16。常规输入 16、输出 4，块长 8。Agent 模板有 4 个节点和一次分叉汇合，开放流量按每秒 1000 个请求、5 ms 观测窗生成。这里的绝对时延不能套用到上面的 27B 模型。

- 可展开当前设置查看 [48 组参数](data/paths-v215-settings.json)。它们是传给 `predict` 的覆盖项。已有路径参数保留，`experiment` 按字段合并。验证时另加 `integrated.contract` 复跑，对比前后终端指标。
- 每条路径先跑 `priced`，即 `integrated=True`，再只修改待测选项。`defaults` 是显式关闭精细计价的旧 API 对照。`changed` 表示相对同一路径基准发生变化的指标。`vs_v2828` 比较同路径、同设置的两版结果。
- 48 个设置 × 8 条路径共 384 组。326 组通过事件和显存检查，其中 201 组改变至少一个终端指标。另 125 组包含基准、本次没有适用工作的开关、没有成为瓶颈的成本和只做观察的报告。8 组旧 API 对照独立统计，50 组输入组合被拒绝。
- 在 v2.8.28 的 224 个同名格子里，154 组数值相同，8 组 CTA 调度结果随[融合、Tile 与 CTA 的联合选择](kernel-choice.md)改变，12 组新增支持，50 组仍受限。静态 CTA 小例的 TTFT 从 0.001018878 ms 变成 0.000967370 ms。改变量只适用于该合成输入。
- 新增支持的 12 组包括连续批次、不排空 PP 和 PD 的视觉输入，上述三条路径加前缀池及 Agent 的 LoRA，以及 PD、开放 PD、前缀池与 Agent 的投机入口。请求剩余输出太短时可能没有可验证的草稿，接受配置不代表每一轮都发起投机。
- 受限项按传入方式划分。旧 `experiment` 的 `output_path`、`formats`、`lifetime`、`locality`、同步 `pipeline.batches` 和自定义 `network.flows` 在 7 条动态路径都被拒绝，共 42 组。`graph` 在不排空 PP 与开放流量被拒绝。统一注入的 `multimodal` 在开放流量和开放 PD 各有视觉、LoRA 两个限制。前缀池和 Agent 的另两组视觉配置会造成父子缓存身份不兼容。相同名词下的动态 `integrated.host`、`arena`、`network.paths` 和请求级 `vision` 有各自的输入约定。
- 数值均为纯理论预测。通过表示在这套假设和指定输入下记录彼此一致，不证明模型等于实机，也不保证 48 项任意叠加都有解。找不到证据时保留 `incomplete`，禁止用未经核验的外部时间戳凑齐提交数。

[上一版 224 组基线](data/paths-v2828.csv)和[本版 384 组明细](data/paths-v215.csv)保留原始数值、计价能力与拒绝原因。未匹配到已声明的拒绝条件时，复跑脚本报错。

### 在 Planner 里要求可复核结果

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
b = s.DEVICES["b200"]
policy = dict(contract=True, tensors=True, operators=dict(sfu_gops=20),
              transactions=dict(l2_bytes=2**20, state="cold"),
              buffering=dict(staged=True, queue_depth=2))
x = s.predict(m, s.Plan(batch=2), prompt=16, output=4, device=b,
              performance_model="hardware_aware", integrated=policy)
assert x.extensions["contract"]["tokens"] == 8
assert x.extensions["contract"]["memory"]["reconstructed_bytes"] == x.peak.total
print(x.pricing["applied"])
print(x.extensions["event_ledger"]["critical_path"])

log = []
grid = dict(plans=[{}], log=log, required=["contract"],
            workload=dict(zero_drop=True, no_truncation=True,
                          required_checks=["contract.submissions", "contract.peak"]),
            variants={"bf16": {}, "fp8": dict(quant="fp8")})
rows = s.search(m, 1, batches=[1, 2], prompt=16, output=4, device=b,
                performance_model="hardware_aware", integrated=policy,
                max_ttft_ms=2000, max_tpot_ms=30, certify=grid)
print([(item["variant"], item["status"]) for item in log])
assert rows
```

#### 从命令行复计算例

在仓库根目录或包含 `examples` 的源码包中执行以下命令。示例文件 `examples/planner/acceptance-policy.json` 选择算子、流水与契约，`examples/planner/acceptance-certify.json` 定义 BF16 和 NVFP4、必需能力及零丢弃条件。用短序列控制追踪文件的体积。

```bash
python -m ifsim search examples/models/qwen3.8-27b --device b200 --cards 1 --batches 1 --prompt 16 --output 2 --performance-model hardware_aware --integrated-config examples/planner/acceptance-policy.json --certify examples/planner/acceptance-certify.json --certificate-log acceptance-log.json > acceptance-result.json
```

`acceptance-log.json` 保留两个候选的分项价格、时延和判定，`acceptance-result.json` 保留第一名和事件证据。本例静态批量为 1，输入 16、输出 2，硬件感知 BF16 与 NVFP4 的 TTFT 分别为 6.886 和 2.006 ms。两者都应包含 `operators`、`staged` 和 `contract`。

#### 验收证据

`contract=True` 会在本次运行自动打开追踪和事件账本。默认采用只观察的 `shadow` 模式。如果已配置 `ledger.mode="charge"`，按原设置计费。显式禁用 `arena` 或 `ledger` 时不能再要求契约。按候选覆盖时，只为未声明的依赖选择自动值。未打开契约的历史调用保持原入口和返回类型。

静态结果读 `extensions["contract"]`，动态结果读 `metrics["contract"]`。`strict` 默认为真，直接预测遇到未核验的结果会抛出 `Incompatible`，认证搜索排除此候选。排查时可用 `integrated={"contract":{"strict":False}}`，从 `failed` 和 `missing` 区分结算错误和证据不足。`required=["contract"]` 只接受真正通过检查的结果。

|检查项|复算方式|主要影响|
|---|---|---|
|`contract.events` 与 `contract.ownership`|事件开始时间取外部就绪时间和所有前驱完成时刻的最大值，结束时间等于开始时间加服务时间。按种子、请求 ID 和 Token 序号逐次比对。|TTFT、平均 TPOT、最慢 ITL|
|`contract.submissions`|逐个核核对事件归属、HBM 字节与关键路径。影子账本只展示投影，收费模式只加一次发射与分配开销。|内核阶段耗时|
|`integrated.attribution`|基础价加上融合、访存、缓冲、设置、算子、分支、通信、前缀和反馈等有符号变化量，等于重定价后的总时长。|变动来源|
|`contract.peak`|每阶段逻辑字节、对齐填充、额外活跃字节和空洞相加，再在阶段、时间和 EP 秩上取最大值。独立 Draft 卡与目标卡分开取峰值。|显存准入|
|`contract.resources`|沿资源占用分段重算有效服务 `Σ Δt × speed`。按所有开始、结束边界扫过同一资源的使用量，重算共享链路流量。|资源争用与排队|
|`contract.speculation`|适用的 PD 投机状态满足 `proposed = verified + rolled_back`，排空后 `pending=0`。|回滚与有效输出|
|`contract.population` 与 `integrated.window`|逐种子核对进入统计窗的请求或任务数，以及窗内实际提交的输出 Token。|开放流量吞吐|
|`contract.pooled`|多种子分别验证后再计算总输出除以总时长，Agent 按总成功任务和有效 Token 数复算。|多次仿真的汇总口径|

静态 `event_ledger.clock_mode` 会区分中点均摊与逐位置计算。中点模式重建的是有效平均时钟。分析位置尖峰应传 `exact_decode=True` 或直接使用动态请求轨迹。排空式 PP 按微批相对时刻释放，不排空 PP 用各 Stage 的实际调度时刻。客户端分组发送时，同一包可以有多个相同的可见时间。

多种子场景在丢弃其余轨迹前保存每次 `monte_carlo.runs[i].contract`。顶层返回汇总证据，代表轨迹只用于逐事件查看。窗口外的排空时间与窗口内的分母分别保留。验收会增加内存开销，尤其是长请求的逐核记录。大规模容量网格可以先按相同口径计价，再对临界点和小型反例打开详细记录。

### 如何确认成本确实进入端到端计算

[31 组正负对照](data/controls-v215.csv)每组运行四遍。先在可以触发机制的负载上改变假设，再在无触发条件或瓶颈不变的负载上做对照。前者必须改变最终指标，后者应在数值容差内保持不变。下列输入用于隔离公式，不能解释成厂商规格。

|假设变化|生效条件|最终指标 A → B|对照条件与结果|
|---|---|---:|---|
|三角求解吞吐从 500 降至 5 GOP/s|截取一层 GDN 和一层 Gated GQA，输入 65|TTFT 0.731275 → 20.351180 ms|纯 GQA 无三角求解，0.000193 ms|
|DMA 队列深度从 3 减至 1|三个缓冲区|TTFT 0.003370 → 0.005611 ms|单缓冲本来就串行，0.006817 ms|
|通信启动从 0 增至 10 μs|专家全跨 EP|TTFT 0.000228 → 0.040228 ms|专家全部本地，0.000191 ms|
|同一 SM 的预留从 1 延长至 2 ms|覆盖第一级流水线|TTFT 1.001269 → 2.001269 ms|预留落在未使用的 SM，0.001269 ms|
|共享图池改为私有图池|捕获两张 CUDA Graph|峰值增加 10,240 B|仅捕获一张，差值 0 B|
|同时驻留改为保守预留|4 个输出位置|峰值增加 768 B|只输出首 Token，差值 0 B|
|回滚每行由 0 增至 10 μs|PD 的草稿全部拒绝|TPOT 0.000133 → 0.015133 ms|全部接受，0.000057 ms|
|Top‑3 改为 Top‑4|TP2 需交换候选|TTFT 增加 0.008889 ns|单卡两者均为两轮本地比较，变化为 0|
|全枚举改为只复核首个控制动作|两卡角色池|卡时 4 → 8 卡·ms|固定选择后仅补做反事实复核，仍为 8 卡·ms|

### 从公式定位到代码和验证

|模块|机制及对应章节|可单独运行的测试文件|
|---|---|---|
|Hardware|[Tile 合法性、SMEM、分段发射和 L2](kernel-choice.md)|`test_kernel_choice.py`|
|Operators|[GDN、Gated GQA、稀疏访问和专家分派](operator-ledger.md)|`test_operator_ledger.py`|
|Execution Engine|[事件所有者与工作图](work-graph.md)、[显存生命周期](event-resources.md)|`test_work_graph.py`、`test_resource_clock.py`|
|Model|[张量依赖、视觉、LoRA 和投机验证](service-paths.md)|`test_service_inputs.py`|
|Distributed|[跨卡流量、占用和迁移](event-resources.md)|`test_resource_clock.py`、`test_decisions.py`|
|Serving|[分块与 SLO](decisions.md)、[前缀和弹性策略](service-paths.md)|`test_service_inputs.py`、`test_control_review.py`|
|Planner|[成本、盲测、筛选和排名翻转](decision-search.md)|`test_economics.py`、`test_blind.py`、`test_screening.py`|
|Validation|本文的事件重建、工作量守恒和兼容基线|`test_acceptance.py`、`test_architecture_v2.py`|

### 复跑顺序

在仓库根目录使用安装了当前 IFSim 源码的 Python。下方输出默认位于 `build/`，不会覆盖文档快照。网格可以在同一份源码和相同配置下用 `--resume` 续跑。切换代码版本或修改假设后应使用新输出路径。

```bash
python -m unittest discover -s tests
python tests/validate_integrated_grid.py
python tests/validate_mixed_paths.py
python examples/planner/path_matrix.py
python examples/planner/price_controls.py
python examples/planner/acceptance_grid.py --workers 3
python examples/planner/acceptance_grid.py --refined --workers 3
python examples/planner/acceptance_focus.py --grid build/b200-v215.csv
python -m mkdocs build --strict
python -m mkdocs build --strict -f mkdocs.offline.yml
```

最后一条命令会将含全文搜索和两张交互表的站点写到 `build/offline/`。直接打开 `acceptance.html` 即可使用。拷贝到其他电脑时要保留同目录的脚本、索引和数据文件。

- 历史 API 基线检查 99 个顶层导出，其中 93 个可调用对象核对签名，另有 6 个冻结的数值算例。独立提取 v2.8.28 的原始测试、模型配置和文档数据后，用 v2.15.0 安装包通过了全部 583 个旧用例。新增诊断记录保留在结果的扩展信息中。原动态批次在未启用 `integrated` 时使用 `math.fsum` 汇总算子价格，避免不同的内核排列在 Python 3.10 上造成末位浮点偏差并传播到迁移时钟。
- 跨硬件与模型测试覆盖 H100、B200、六种模型配置、五种精度和两种硬件模型的 320 组有效或受限组合。252 组通过，68 组因精度或 DCP 分片约束按预期拒绝。
- 额外 120 组交叉测试覆盖异长请求、排空与不排空 PP、开放流量、PD、MoE、缓存、采样等。108 组通过并逐请求核对时间，12 组因流水级数超过模型层数或流式入口限制而拒绝。这些网格之间存在交集，不能相加作为覆盖率。
