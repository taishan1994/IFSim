# IFSim 开发日志

每次更新代码、公式、配置、示例、测试或文档时同步维护本文件。按本地日期倒序排列，同日同版本追加条目。版本号以 pyproject.toml 为准。每条说明改动、影响范围和验证结果，尚未发布的改动标注为开发中。

## 2026-12-29 · v2.24.49（开发中）

- **核验 V4.1 主干**。对照官方 08c8657 的 text_config 和 inference/model.py，支持嵌套配置、40 层双库注意力、4 个 KV 源、8 个索引源、跨层选择复用、索引归约和分组低秩输出。保留部署指定的复制式 Embedding，并修正驻留容量。
- **跨查询访存**。分开累计有效位置对和物理读行。连续窗口求并集，压缩分支按分组期望并集估算。通用 MLA/DSA 在 Top-K 覆盖全窗口时按唯一行计显存下界。逻辑页预留覆盖完整共享历史。
- **Engram**。层 1、14 入口分别计价一次。混合批次每层仅读一份投影矩阵，保留逐位置查表、可见 DMA 尾部和门控。更新 27 张算子图对应账本，旧图单独归档。
- **回放**。三种子、每点 10C 个闭环请求，原页预算扫描输入 C=1–19 及输出 C=1–17。TTFT ≤ 2 s 下 C=1–5 输入并列 20398.05 token/s。TPOT ≤ 30 ms 下原预算 C=17 输出 613.98 token/s。另在 65536 页下补扫 C=18–27，C=25 输出 802.14 token/s、TPOT 29.809 ms，C=26 为 30.202 ms。均为理论估计。
- **验证**。新增 7 项专项回归。全量 781 项测试和 252 个子测试通过，逐点核对 138 次回放的请求数、种子、吞吐及 SLO，MkDocs 严格构建通过。
- **DeepSeek-V4.1-Flash 推理性能瓶颈分析**。新增独立章节、四张图、逐算子账本和可复现脚本。Planner 通过 trace_operator_work 上下文记录逐轮算子流量、计算资源时间与主要限制，保持 predict 签名和默认输出。按事件区间验证整机耗时、排队、TTFT 与 TPOT 守恒。
- **工作点与敏感性**。C=5 三类归约占 44.26%，50 条请求中有 46 条 TTFT 超过 2 s。C=25 路由专家矩阵乘占 65.11%，混合轮贡献 9.303 ms/token，P99 ITL 达 402.57 ms。两工作点共 36 次三种子配对回放，对比显存、PCIe、矩阵算力、接受率和预取重叠。分别列出固定并发收益与 Amdahl 上限。
- **回归与网页**。全量 782 项测试及 252 个子测试通过。MkDocs 严格构建通过，检查 1400 px 和 390 px 页面、四张图与十张表。

## 2026-12-29 · v2.24.48（开发中）

- **DeepSeek 逐算子计算图**。新增 27 张独立 SVG 及生成脚本，对照两份静态账本列出各图的计时字段。区分可并行分支和实际重叠，标注 Engram 层数重复风险与首 Token 计时边界。

## 2026-12-28 · v2.24.48（开发中）

- **大算子依赖总图**。新增 `pro6000_cost_dependency.py` 和 `deepseek-v41-cost-dependency.png`，把模型主链、层内串并行关系、Engram 旁路、Chunked Prefill、Continuous Batching、Decode、DSpark 接受路径以及 TTFT、TPOT、吞吐汇总放到同一张图中。
- **大算子计价文档**。新增 `docs/deepseek-v41-cost-model.md`，逐项整理 Embedding、RMSNorm、投影、DSA、MLA、TP Reduce、Router、Grouped MoE、Engram、LM Head、量化和端到端 TTFT/TPOT/吞吐公式，并说明 Kernel DAG 的关键路径合成。
- **整体结构图重绘**。将原先交叉较多的层内 DAG 改为端到端主链、MLA/DSA 子模块、Grouped MoE 容器和 Engram 独立旁路，使用统一配色与单向依赖箭头，减少文字和连线重叠。
- **DeepSeek-V4.1-Flash-1017 理论搜索接入**。新增官方配置映射、Engram 算子计价、PRO 6000 Server Edition 执行剖面和同 NUMA PCIe switch 拓扑。FP8 主线性层、FP4 路由专家、FP8 KV、DSA、DSpark、chunked prefill 和 decode CUDA Graph 通过统一 Planner 参与端到端计算。
- **双场景吞吐搜索**。新增 `examples/models/deepseek-v41-flash-1017/pro6000_search.py`，搜索 `10×并发` 请求集合下的 TTFT 与 TPOT 约束，并生成 JSON/CSV 证据。当前纯理论结果为 TTFT 场景 C=1、输入吞吐 6594.49 token/s，TPOT 场景 C=11、输出吞吐 354.52 token/s。
- **文档**。新增 `docs/deepseek-v41-pro6000.md` 并加入 MkDocs 左侧部署分析菜单，明确公式口径、假设和未校准边界。
- **算子级证据**。新增 `pro6000-operator-breakdown.json`，记录两个赢家场景的 Prefill/Decode 算子 ledger、显存阶段、TP4 reduce 通信、Replay 峰值和 TTFT/TPOT 分解。文档明确区分静态 Kernel Ledger 与 chunked replay 的请求级时钟，避免把累计批次耗时直接当作单请求延迟。
- **可视化**。新增 `pro6000_visualize.py` 和 `pro6000-e2e-breakdown.png`，将请求级时间线、算子累计耗时和 TP4 通信堆叠图加入部署文档，图表复用 JSON 证据并可重复生成。
- **论文风格重绘**。将图表改为紧凑的 NeurIPS/PaperBanana 风格，移除条形内部重叠文本，改用统一图例、纵轴标签、低饱和色板和细网格线，并同步更新 `docs/assets` 中的文档图片。
- **Layer 级执行图**。新增 `pro6000_layer_breakdown.py`、`pro6000-layer-breakdown.json` 和 Layer 依赖图。每层拆成 Residual、MLA/DSA、TP Reduce、MoE/FFN、Engram 五类大算子，并记录小算子、串行边、并行组和通信账本。
- **Engram CPU offload 与预取**。Engram 表项按 CPU RAM 常驻、64 GB/s 理论 DMA 传输和 80% 预取重叠计价，未覆盖的 DMA 尾部作为 `engram_prefetch` 进入 Layer 和 phase critical path。修复滑窗 `dataclass.replace` 丢失 V4.1 元数据的问题。
- **快速纯理论搜索**。默认候选搜索改用缓存的静态 Layer/Kernel Ledger 加批次仲裁公式，避免对每个候选重复展开十倍请求的事件 Replay。完整逐请求 Replay 保留为 `IFSIM_FULL_REPLAY=1` 的显式验收模式。新的 Engram 预取口径下，TTFT 场景为 C=1、6581.34 token/s，TPOT 场景为 C=10、318.71 token/s。
- **Continuous Batching Replay 验证**。修复 packed lanes 中 Engram 节点未进入 Program DAG 的问题，新增 `pro6000-continuous-replay.json`。使用动态请求补位和 DSpark 请求级路径验证 C=1、C=10、C=11、C=12，最终 C=1 的 TTFT 为 1242.25 ms，C=11 的 TPOT 为 28.78 ms，C=12 的 TPOT 为 31.24 ms，因此 Continuous Batching 下最大有效并发为 C=11。
- **Embedding 与链路口径修正**。DeepSeek-V4.1 的词表 Embedding 改为 4 卡复制，不再进行 TP 或 Embedding All-Reduce。RTX PRO 6000 Server Edition 同 NUMA PCIe Gen5 x16 理论链路统一为 64 GB/s，并重新计算通信、显存和 Continuous Batching 结果。
- **整体结构图**。新增 `pro6000_model_structure.py` 和 `deepseek-v41-flash-model-structure.png`，展示输入、Embedding、40 层 Transformer、Engram 预取、MLA/DSA、Grouped MoE、RMSNorm、LM Head 到采样的端到端结构。图中展开代表层并标注串行、并行和汇合依赖。
- **验证**。全量 774 个测试、252 个子测试和严格 MkDocs 构建通过。

版本约定为较大的功能版本递增中间位，日常小功能、修复和文档调整优先递增末位，例如 v1.13.0 后的小改动使用 v1.13.1。

## 2026-12-28 · v2.24.47（开发中）

- **示例目录整理**。将示例按 `models`、`planner`、`serving` 和 `distributed` 分组，模型配置与模型专属算例统一放入 `examples/models`，并同步修正 README、文档、源码钩子和测试中的路径引用。脚本生成的 CSV、JSON 和图表继续与所属脚本同目录，保持复现命令和 API 兼容。全量 774 个测试及 252 个子测试通过；当前环境未安装 MkDocs，严格文档构建未能启动。
- **统一理论回归矩阵**。新增跨静态与开放流量路径的回归摘要，汇总 fits、TTFT、TPOT 和峰值显存，作为本阶段最终证据出口。
- 至此 v2.24.39 至 v2.24.47 规划项全部实现，完整测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.46（开发中）

- **端到端守恒合同**。Planner 结果新增请求数、时间线和整体 `conservation` 证据，统一检查理论结果是否满足基本守恒关系。

## 2026-12-28 · v2.24.45（开发中）

- **校准不确定性传播**。校准置信度生成运行时、显存和网络因子区间，并进入统一证据契约，供 TTFT、TPOT、吞吐、容量和成本分析引用。

## 2026-12-28 · v2.24.44（开发中）

- **显存 allocator 精细模型**。新增碎片因子、工作区和 CUDA Graph 池的理论预留摘要，显存校准因子会进入保留字节计算。

## 2026-12-28 · v2.24.43（开发中）

- **成本口径合同**。统一记录成本指标、统计窗口、排空是否计入、分母类型和种子范围，避免不同搜索入口的单位成本被误比较。

## 2026-12-28 · v2.24.42（开发中）

- **结构化鲁棒 SLO 失败证据**。新增场景、种子、约束、观测值和来源字段，统一取代只返回字符串的失败描述。

## 2026-12-28 · v2.24.41（开发中）

- **统一 Pareto 指标注册表**。新增 `pareto_registry`，统一指标名称和最大化/最小化方向，并写入 `pareto_contract`。

## 2026-12-28 · v2.24.40（开发中）

- **统一 ClockContract**。为静态、开放流量 Replay 和动态路径记录 arrival、admission、compute、transfer、completion、drain、billing 七类理论时钟。

## 2026-12-28 · v2.24.39（开发中）

- **显存与网络校准参与端到端计算**。显存因子进入峰值显存与 fits 判断，网络因子在存在理论 network_ms 时进入 TTFT、TPOT 和输出吞吐，校准结果继续进入成本和证据。
- 24 项专项测试通过，完整测试与文档构建在阶段收尾时复核。

## 2026-12-28 · v2.24.38（开发中）

- **纯理论校准接口**。`sensitivity.fine_charge.calibration` 支持运行时、显存和网络校准因子，校准后的精细开销进入事件重放、鲁棒 SLO 和成本 Pareto，并写入统一证据契约。
- 同步 docs/execution-search.md。校准专项、774 项全量测试、API 黄金签名检查和双模式严格文档构建通过。

## 2026-12-28 · v2.24.37（开发中）

- **跨场景鲁棒门控修复**。修复容量 Pareto 的 `capacity` 指标映射，新增场景限定的鲁棒失败聚合，避免跨场景证据只记录不门控。
- 同步 docs/execution-search.md。773 项全量测试、API 黄金签名检查和双模式严格文档构建通过后收尾。

## 2026-12-28 · v2.24.36（开发中）

- **容量与成本 Pareto 联合搜索**。容量配置支持 `pareto` 和 `pareto_metrics`，训练与 holdout 场景统一执行精细鲁棒 SLO 门控，只有通过门控的候选才进入非支配集。
- 同步 docs/execution-search.md。773 项全量测试、API 黄金签名检查和双模式严格文档构建通过后收尾。

## 2026-12-28 · v2.24.35（开发中）

- **跨场景证据聚合与鲁棒成本 Pareto**。新增统一 `evidence_api.aggregate`，汇总场景级事件重放、鲁棒 SLO 违规和精细成本。Certification、Frontier 和 Billing 统一保留聚合证据与精细门控结果。
- 同步 docs/execution-search.md。773 项全量测试、API 黄金签名检查和双模式严格文档构建通过后收尾。

## 2026-12-28 · v2.24.34（开发中）

- **Frontier 与 Billing 证据消费**。鲁棒 Frontier 使用事件重放后的精细成本，并保留统一证据、事件重放和鲁棒 SLO。Billing 候选同步输出 `evidence_contract`，完成成本路径证据闭环。
- 同步 docs/execution-search.md。773 项全量测试、API 黄金签名检查和在线/离线双模式严格文档构建通过。

## 2026-12-28 · v2.24.33（开发中）

- **多场景鲁棒 SLO、容量搜索与统一证据闭环**。事件级重放摘要随 certification 场景进入 `evidence_contract`，容量结果同步保存 `fine_robust`、`event_replay` 和统一证据。保持旧证书、容量和计价字段兼容。
- 同步 docs/execution-search.md。773 项全量测试、API 黄金签名检查和在线/离线双模式严格文档构建通过。

## 2026-12-28 · v2.24.32（开发中）

- **事件重放多候选成本与 Pareto 联合搜索**。开放流量候选先完成精细事件重放，再按有效 QPS、P99 延迟和单位达标成本进行非支配筛选。新增 `pareto`、`pareto_metrics`、`fine_search.dynamic_cost` 和 `fine_multi_search` 证据，保留单目标搜索和旧 API 行为。
- 同步 docs/execution-search.md 与 docs/search.md。23 项开放流量测试、773 项全量测试、API 黄金签名检查和在线/离线双模式严格文档构建通过。

## 2026-12-28 · v2.24.31（开发中）

- **开放流量事件级精细重放**。新增 `event_replay=True`，让精细 Prefill/Decode 增量进入 Replay 事件循环并影响后续排队、超时、扩缩容、QPS 和成本。
- **重放计费一致性修复**。事件时钟已经包含理论增量时，第二次 `finish`、SLO projection 和 sensitivity 不再重复叠加同一笔开销，同时保持旧 API 签名不变。
- 同步 docs/execution-search.md。事件与精细专项测试、772 项全量测试和双模式严格文档构建通过，API 黄金签名检查通过。

## 2026-12-28 · v2.24.30（开发中）

- **鲁棒配置校验**。校验精细鲁棒置信度和 SLO 阈值，非法理论约束在入口处明确拒绝。
- 同步 docs/execution-search.md。74 项统一执行专项测试、770 项全量测试、精细模块 Ruff 检查和双模式严格文档构建通过。

## 2026-12-28 · v2.24.29（开发中）

- **精细证据启用守卫**。成本候选只有真正启用精细计价时才写入 `fine_search.cost`，避免旧路径被误标为精细证据。
- 同步 docs/execution-search.md。74 项统一执行专项测试、770 项全量测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.28（开发中）

- **精细成本证据**。成本候选的 `fine_search` 同步写入单位成本和达标成本，独立 Pareto 与审计读取统一 billing 结果。
- 同步 docs/execution-search.md。74 项统一执行专项测试、770 项全量测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.27（开发中）

- **精细流量汇总一致性**。同步更新顶层和逐种子延迟分布、最大间隔及单位达标成本，保证请求轨迹、运行记录和成本目标使用同一理论增量。
- 同步 docs/execution-search.md。73 项统一执行专项测试、769 项全量测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.26（开发中）

- **精细门控全入口覆盖**。`refinement` 和 `frontier` 复用统一 `fine_robust` 门控，粗筛、精算和情景前沿不再保留违反已声明精细边界的候选。
- 同步 docs/execution-search.md。73 项统一执行专项测试、769 项全量测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.25（开发中）

- **精细流量账本**。精细计价同步平移请求级 Token 时间，按种子更新 `good`、成功率和有效 QPS，减少成本与 SLO 搜索读取旧轨迹的偏差。
- 同步 docs/execution-search.md。73 项统一执行专项测试、769 项全量测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.24（开发中）

- **精细 Frontier 延迟**。`pricing.fine_search` 新增端到端理论延迟和总时长摘要，`frontier` 的静态与开放流量场景读取精细延迟。
- 同步 docs/execution-search.md。72 项统一执行专项测试、768 项全量测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.23（开发中）

- **鲁棒精细 SLO 约束**。新增 `fine_robust` 准入门控，支持有限敏感性上界、下界、置信度和 `require=True`，容量与认证搜索共享同一失败原因。
- 同步 docs/execution-search.md。72 项统一执行专项测试、768 项全量测试和双模式严格文档构建通过。

## 2026-12-28 · v2.24.22（开发中）

- **搜索与成本审计闭环**。容量结果和成本候选统一附带精细搜索、鲁棒 SLO、计价和契约证据，完成 Pareto、容量、成本和鲁棒 SLO 的统一参与。
- 同步 docs/execution-search.md。71 项统一执行专项测试、767 项全量测试、Ruff 和双模式严格文档构建通过。

## 2026-12-28 · v2.24.21（开发中）

- **精细鲁棒 SLO**。新增 `pricing.fine_robust`，基于精细敏感性行输出 TTFT、TPOT、吞吐的有限理论上下界、均值和置信度。
- 同步 docs/execution-search.md。70 项统一执行专项测试、766 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.20（开发中）

- **精细 Pareto 前沿**。Pareto 比较优先读取 `pricing.fine_search`，让精细 TTFT、TPOT 和吞吐参与非支配集计算，历史候选继续使用顶层指标。
- 同步 docs/execution-search.md。69 项统一执行专项测试、765 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.19（开发中）

- **统一总时长与成本计价**。精细计价同步更新 Continuous、PD 的 `elapsed_ms` 和吞吐，使容量与成本搜索读取统一理论总时长。
- 同步 docs/execution-search.md。68 项统一执行专项测试、764 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.18（开发中）

- **精细模型统一证据出口**。将精细计价、SLO 投影、搜索摘要、敏感性扫描和严格契约同步到 `evidence_contract` 与 `freeze`，完成跨路径精细计价阶段闭环。
- 同步 docs/execution-search.md。67 项统一执行专项测试、763 项全量测试、Ruff 和双模式严格文档构建通过。

## 2026-12-28 · v2.24.17（开发中）

- **精细计价敏感性**。新增 `pricing.fine_sensitivity`，按理论开销缩放系数输出 TTFT、TPOT、吞吐和总开销扫描，并检查单调性。
- 同步 docs/execution-search.md。66 项统一执行专项测试、762 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.16（开发中）

- **精细搜索候选摘要**。新增 `pricing.fine_search`，统一输出精细计价后的 TTFT、TPOT、吞吐、SLO 和目标分数，供不同 Planner 搜索入口复用。
- 同步 docs/execution-search.md。65 项统一执行专项测试、761 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.15（开发中）

- **跨路径精细计价**。统一 `fine_charge` 支持标量 Prediction、Continuous Batching、PD、Traffic 和 OpenPD 的指标结构，保留分布增量并在可用总时长上调整理论吞吐。
- 同步 docs/execution-search.md。64 项统一执行专项测试、760 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.14（开发中）

- **严格精细计价守卫**。新增 `fine_charge.require`，对缺少精细模型证据或不支持 TTFT/TPOT 投影的候选接入统一 `missing` 拒绝路径，默认关闭保持 API 和旧结果兼容。
- 同步 docs/execution-search.md。63 项统一执行专项测试、759 项全量测试、Ruff 和双模式严格文档构建通过。

## 2026-12-28 · v2.24.13（开发中）

- **Cache 与 Agent 场景适配**。Prefix Cache 读取已提交的回读、卸载、预取和等待时间，Agent 读取工具忙时与 Monte Carlo 任务摘要，接入精细效果和显式计价。
- 同步 docs/execution-search.md。63 项统一执行专项测试、758 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.12（开发中）

- **精细计价 SLO 投影**。新增 `pricing.fine_projection`，保存精细计价前后 TTFT、TPOT、输出吞吐、总时长和目标 SLO 判定。
- 同步 docs/execution-search.md。62 项统一执行专项测试、758 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.11（开发中）

- **显式精细模型计价**。新增 `integrated.sensitivity.fine_charge`，按选中模型、Prefill/Decode 阶段和缩放系数将理论开销加入 TTFT、TPOT 与输出吞吐。默认关闭，旧调用数值保持不变。
- 同步 docs/execution-search.md。61 项统一执行专项测试、757 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.9（开发中）

- **精细模型资源与容量影响**。新增 `fine_models.resource_effects`，把精细模型理论时间映射到已提交资源和预留工作量，保留容量证据并报告分摊结果。
- 同步 docs/execution-search.md。58 项统一执行专项测试、754 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.8（开发中）

- **逐 Kernel 归属**。新增 `fine_models.kernel_attribution`，把统一时钟跨度按理论 lowering 注册表守恒分摊到层和算子，并报告总时长与守恒误差。
- 同步 docs/execution-search.md。57 项统一执行专项测试、753 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.7（开发中）

- **精细模型效果账本**。新增 `pricing.fine_effects`，统一登记 lowering、并行布局、Graph、Cache、Agent、抢占以及 Fusion/Tile 的选中候选、理论时间、收费证据和端到端状态。候选搜索不会被自动冒充运行时收费。
- 同步 docs/execution-search.md。56 项统一执行专项测试、752 项全量测试和 Ruff 通过。

## 2026-12-28 · v2.24.6（开发中）

- **全局 Fusion 与 Tile 搜索**。增加 Fusion 与 Tile 的联合有界候选搜索、穷举标志和全局候选摘要，并接入 pricing.fine_models。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.24.5（开发中）

- **抢占、取消与资源回收**。增加 SM 抢占、暂停、Drain、请求取消和已完成工作保留模型，报告抢占增加时间、取消回收量和剩余工作。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.24.4（开发中）

- **全局 Stream 与 DMA 资源调度**。补充 Compute、CUDA Stream、DMA Engine 和网络事件的统一排队与资源并集统计，保留优先级和队列等待证据。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.24.3（开发中）

- **CUDA Graph 动态形状和统一提交时钟**。增加 Graph Shape Hit、Eager Fallback、全局 Stream/DMA 调度、SM 抢占账本和 Tile 候选摘要，并将这些结果接入 pricing.resource_arbitration 与 pricing.fine_models。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.24.2（开发中）

- **统一 Planner 证据接口**。新增 planner.evidence_api，统一 normalize 和 require 接口，并让 certify 等搜索结果附带 evidence_contract。保留旧 evidence.missing、pricing.required 和旧搜索参数。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.24.1（开发中）

- **严格未覆盖资源模式**。新增 integrated.strict_uncovered。Timeline 中无法映射到 SM、HBM、DMA、NIC、Fabric 或已声明 Path 的资源会在严格模式下直接进入缺失证据并拒绝候选，默认模式保持兼容。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.24.0（开发中）

- **数值敏感性参与度**。新增 planner.sensitivity 的 A/B 数值比较，逐字段记录 TTFT、TPOT、吞吐、总时长和显存变化，并将比较结果作为统一参与度证据。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.8（开发中）

- **统一架构参与度冻结**。将参与度、统一时钟、因果归因、硬件运行、资源仲裁、覆盖度和纯理论声明统一挂到 pricing 结果，冻结 API 兼容性和未参与模型清单。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.7（开发中）

- **覆盖度与可信度报告**。增加启用、调度、收费和端到端覆盖度汇总。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.6（开发中）

- **理论校准接口**。增加独立的理论值误差区间接口，校准数据不会静默覆盖纯理论结果。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.5（开发中）

- **约束冲突解释**。增加 Planner 失败原因去重和最小冲突集合输出。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.4（开发中）

- **全局 Pareto 搜索**。增加 TTFT、TPOT、成本等多目标候选的非支配集计算。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.3（开发中）

- **鲁棒 SLO 边界**。增加有限样本的上下界、均值和置信度记录，不把有限窗口当作无限稳定性证明。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.2（开发中）

- **Agent 工具闭环摘要**。增加并行工具层级、失败率、重试和有效 Token 的理论端到端摘要。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.1（开发中）

- **Cache 读取与预取流水**。增加 Prefix Cache 回读、预取和重计算的端到端决策摘要。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.23.0（开发中）

- **物理 Collective 计价**。增加 Ring 和 Tree 集体通信的消息量、跳数和带宽理论计价.
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.9（开发中）

- **统一并行布局搜索**。增加 TP、PP、DP、EP、CP 的统一理论布局候选和库存裁剪.
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.8（开发中）

- **模型到 Kernel Lowering**。根据 layer_types 生成可追踪的算子和 Kernel 注册表，标记未解析层.
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.7（开发中）

- **全局 Fusion 候选搜索**。增加有界全局融合候选、穷举标志和局部最优界限报告。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.6（开发中）

- **CUDA Graph 生命周期**。增加 Capture、Replay、Shape Hit、Eager Fallback 和命中率的统一理论账本。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.5（开发中）

- **全局资源仲裁账本**。增加统一资源窗口与已提交事件的重叠计算，报告 SM、HBM、DMA、NIC 和链路保留工作量。未映射资源仍保留 uncovered 诊断。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.4（开发中）

- **动态硬件运行因子**。增加占用率、频率、HBM 和标量路径的纯理论运行因子摘要，并写入 pricing.hardware_runtime。未传运行因子时保持原有峰值模型。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.3（开发中）

- **端到端因果归因**。新增 attribution 账本，将可见 TTFT、TPOT、吞吐、队列和容量结果映射到已提交证据、关键跨度和资源工作量。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.2（开发中）

- **统一静态与动态关键路径时钟**。新增统一 Critical Path 账本，静态、连续批处理、开放流量、PD 和 Agent 都输出归一化事件跨度。兼容旧指标，未替换既有调度器。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.1（开发中）

- **精细模型参与度登记**。新增 pricing.participation，逐项记录启用、调度、观测、收费、端到端生效和未覆盖原因。旧 metrics 和 API 不变。
- 同步 docs/execution-search.md。统一执行专项测试通过。

## 2026-12-28 · v2.22.0（开发中）

- **冻结第二轮端到端基线**。沿用 v2.15.0 的参数，384 组中 376 组通过契约、8 组保留旧 API。R01–R50 全部支持，38 组改变 TTFT 或 TPOT，7 组只改变峰值显存，5 组微批上限生效但指标相同。保存逐项事件、参数、原始异常与反例原因。
- 补齐客户端可见延迟和显存跨度证据，隔离预测试排与匿名资产，复核共享传输、不同历史长度和严格准入。新增输出处理改变候选排名的示例。有限缓冲递推只缓存不可变输入的标量结果，保留逐 Tile 追踪。
- 单元测试 736 项通过。320 组组合与 120 组混合回归分别为 252 / 68 和 110 / 10（可行 / 预期拒绝），31 组正向、31 组负向及原 50 组反例通过。网页和离线文档严格构建通过，离线页在 390 与 1390 像素宽度下完成交互检查。
- 重新计算 Qwen3.8-27B 单卡 B200 常规与精细网格各 128 点，各自与 v2.15.0 同配置逐行一致。硬件感知下 BF16、NVFP4 的最大达标并发分别为 7、15，启用算子分解与 Tile 流水后为 5、14。按 docs/data/grid-v222.json 复核。结果均为纯理论仿真。
- 同步 docs/execution-search.md。统一执行专项测试 40 项通过。

## 2026-12-28 · v2.21.2（开发中）

- **可持续 QPS 与尾部边界**。certify.stability.windows_ms 让每个候选按相同种子重放多个观察窗，同时检查积压斜率、P95/P99 和原有成功率。min_tail 默认 100，样本不足保留未决。qps_grid 给出有限搜索网格上的可行最高值和含未决点的上界，不外推长期稳定性。
- 同步 docs/execution-search.md。统一执行专项测试 28 项通过。

## 2026-12-28 · v2.21.1（开发中）

- **统一候选和有效吞吐分母**。搜索目标 good_token_throughput 令 certify、capacity、frontier 和 refinement 共享逐种子候选记录及最差达标 Token/s 排序。流量按窗口内达标 Token 计，缺少逐 Token 时钟的任务按完成时刻计最终输出。成本与能耗保留到排空的卡时积分，缺失费率保持未知。
- 同步 docs/execution-search.md。统一执行专项测试 27 项通过。

## 2026-12-28 · v2.21.0（开发中）

- **滚动预测复核完整动作序列**。control.sequences=True 将角色或 P/D 数量与 Chunk 的组合在每个未来窗口做笛卡尔积，用相同因果预测和独立事件时钟回放完整序列，执行第一个动作后滚动重算。超出 max_sequences 明确拒绝，check_all 可核对短名单在当前动作域内的差距。
- 同步 docs/execution-search.md。统一执行专项测试 26 项通过。

## 2026-12-28 · v2.20.2（开发中）

- **真实完成时刻驱动释放**。arena.retire_us 在真实批次完成后继续保留本轮附加工作区地址，按 Worker、阶段维护释放栅栏。尚未释放的跨度与外部租约共同参与碎片和容量准入，等待最近释放点后重试。排除已计入的外部租约和持久 Graph 池，迁移源页沿用 DMA 完成事件。
- 同步 docs/execution-search.md。统一执行专项测试 25 项通过。

## 2026-12-28 · v2.20.1（开发中）

- **跨轮 MoE 与投机联合路由**。routing.request_routes 以请求 ID 绑定每个位置的专家偏好序列。编译缓存键包含来源、历史位置和验证节点，按层记录各分块的 request_nodes。所有已验证行参与分派、容量和跨 EP 字节计算，丢弃或回滚不退还计算，后续历史由实际提交长度决定。
- 同步 docs/execution-search.md。统一执行专项测试 24 项通过。

## 2026-12-28 · v2.20.0（开发中）

- **统一混合层内部依赖**。operators.hybrid 开启 MLA、树验证、门控、索引与归约分解。QK 与 PV 依维度拆分，树模型区分实际与填充对数。dependency_ns 逐条串行依赖计同步，SFU 与三角求解沿用独立吞吐。子步骤替换原计算项，保留发射次数和已有硬件下界。
- 同步 docs/execution-search.md。统一执行专项测试 23 项通过。

## 2026-12-28 · v2.19.2（开发中）

- **用最终代价复选融合和 Tile**。fusion.replay_top=K 时按动态规划筛出 K 条不同发射方案，从相同缓存和张量状态重放访存、子步骤、流水、资源仲裁与账本，再提交最短方案。报告复选次序、节省量及是否穷举。目标为阶段内部服务时间，整机通信和后续队列仍由 Planner 计算，未遍历的方案没有误差上界。
- 同步 docs/execution-search.md。统一执行专项测试 22 项通过。

## 2026-12-28 · v2.19.1（开发中）

- **逐秩稀疏与分页访问**。access.rank_pages 按页号模分片数分配 KV，逐秩计算 sector 对齐后的事务字节，慢秩与已计随机访存下界取最大。DSA 可传有序 selected_positions，历史中可用位置不足时保留原解析布局。同步兼容历史矩阵读取和列表式静态投机报告。
- 同步 docs/execution-search.md。统一执行专项测试 21 项通过。

## 2026-12-28 · v2.19.0（开发中）

- **请求级 KV 与状态缓存**。跨轮缓存按请求历史长度比例分配逻辑 KV 字节，稳定排序后用累计取整差守恒，固定大小的状态仍按请求分配。transactions.history_page_bytes 开启分页，sets 和 ways 控制对象组相联，CRC32 决定组号。未给出物理地址时这是一种冲突假设。
- 同步 docs/execution-search.md。统一执行专项测试 20 项通过。

## 2026-12-28 · v2.18.3（开发中）

- **重审原 50 格及替代接口**。原样复跑 `examples/planner/path_matrix.py`，从 paths-v215.csv 提取的 50 格全部 checked。全矩阵 376 格通过契约、8 格为历史 API 对照。输出 -resolved.csv 保留旧拒绝原因及新指标。逐格注入非法输入，并联合检查七类配置。
- 同步 docs/execution-search.md。统一执行专项测试 19 项通过。

## 2026-12-28 · v2.18.2（开发中）

- **多轮资产继承与隔离**。DAG 的默认图片只绑定根节点。历史图片随父上下文继承，新图显式传入 vision。按命名空间、资产 ID、适配器及图像参数分配不与文本冲突的占位符。同一 Worker 复用已编码资产，跨域父子仍拒绝。
- 同步 docs/execution-search.md。统一执行专项测试 17 项通过。

## 2026-12-28 · v2.18.1（开发中）

- **开放流量多 LoRA**。开放流量按租户与 adapter ID 共同划分权重身份。tenants 可指定适配器，cold=True 按缺页权重 / 有效带宽计算装载。活动权重受保护，adapter_capacity_bytes 限制每个 Worker 的驻留集合，超限时先驱逐最久未用项。独立 P、D 分别装载。
- 同步 docs/execution-search.md。统一执行专项测试 16 项通过。

## 2026-12-28 · v2.18.0（开发中）

- **开放流量视觉输入**。普通与分离开放流量先用种子生成配对到达，再按租户绑定图像。vision 可作为默认配置，tenants 下的同名字段覆盖默认值。编码依赖和插入行进入请求的实际首轮，未调度请求不产生编码事件。
- 同步 docs/execution-search.md。统一执行专项测试 15 项通过。

## 2026-12-28 · v2.17.3（开发中）

- **跨池统一资源时间线**。为 PD、前缀池与 Agent 增加物理卡起始编号，P 在前，独立 D 在后，共池复用编号。按外部预留窗口边界分段，组内最窄可用份额限制执行速度，容量不足等待冲突租约释放。该保守组级上界不区分同卡不同执行单元；DMA、跨池流和 Draft 仍按各自链路需求仲裁。
- 同步 docs/execution-search.md。统一执行专项测试 14 项通过。

## 2026-12-28 · v2.17.2（开发中）

- **动态显式网络流**。动态 network.flows 按阶段注入额外传输。arrival_ms 相对批次起点，依赖完成与到达取晚。单流耗时为字节 / (10⁶ × 最窄链路 GB/s)，同向链路按负载竞争，各跳独立累计字节。流 ID 必须唯一，跨轮并发由执行引擎另行处理。
- 同步 docs/execution-search.md。统一执行专项测试 13 项通过。

## 2026-12-28 · v2.17.1（开发中）

- **让自定义图进入在途流水**。显式时长的阶段 DAG 在每轮按 prefill、decode 或 mixed 分派，指定同一合法 PP stage。依赖、流顺序与共享负载决定关键路径，作为前置 Kernel 进入流水；引用已有 operator 的替换图继续由原执行器处理。
- 同步 docs/execution-search.md。统一执行专项测试 12 项通过。

## 2026-12-28 · v2.17.0（开发中）

- **统一微批和阶段计划**。动态 `pipeline.batches=[1,2]` 定义按提交次数循环的微批人数上限。流式按副本推进，PD 的 P 与 D 分别计数。允许到达不足的尾批，原槽位上限仍有效，禁止同一计划再给出独立 streaming 控制。
- 同步 docs/execution-search.md。统一执行专项测试 11 项通过。

## 2026-12-28 · v2.16.3（开发中）

- **访存轨迹进入动态缓存**。动态 locality 将每轮附加访存链作为独立依赖。按 Worker 和 EP Rank 复制 LRU 状态，选中后提交。默认写穿，writeback=True 时脏对象被驱逐才写回。IO 时间取 HBM 与 L2 两者最大值，双缓冲只隐藏非首尾重叠。
- 同步 docs/execution-search.md。统一执行专项测试 10 项通过。

## 2026-12-28 · v2.16.2（开发中）

- **动态格式与精度转换**。静态与动态共用 transport 公式。逐张量分开 payload、scale、zero 和对齐，源与目的耗时各取访存、转换二者的最大值，中间加线上传输。相同格式转换为零，显式搬运仍产生字节。默认按无历史首块计费，per_token 按 Decode 行，常驻目标与临时线格式分别进入显存。
- 同步 docs/execution-search.md。统一执行专项测试 9 项通过。

## 2026-12-28 · v2.16.1（开发中）

- **动态分配与释放**。动态 lifetime 默认按轮复用工作区，按 stage 和 storage 合并重叠分配。指定 `axis="clock"` 时映射为物理时间租约并启用时间线。默认对齐 256 B，释放边界取取消与完成的较早者再加 delay_ms。不允许多个分配器重复声明。
- 同步 docs/execution-search.md。统一执行专项测试 8 项通过。

## 2026-12-28 · v2.16.0（开发中）

- **统一动态输出路径**。动态 `experiment.output_path` 降为 Host 输入队列、同步采样、反分词与分包服务。每 Token 服务时间为 10⁶ / TPS 微秒，往返网络延迟均分，线速从 GB/s 换成 Mbps。与显式 host 重复声明时拒绝。
- 同步 docs/execution-search.md。统一执行专项测试 7 项通过。

## 2026-12-28 · v2.15.6（开发中）

- **禁止未执行的资源约束被当作已满足**。直接调用可检查 `pricing.uncovered`。认证搜索自动排除缺少执行时钟的外部预留和租约候选。一般路径不要求无通信的请求产生网络字节，必须走指定链路时使用 paths 证据。
- 同步 docs/execution-search.md。统一执行专项测试 6 项通过。

## 2026-12-28 · v2.15.5（开发中）

- **修复外部租约的峰值复算**。外部租约在 [start, end + delay) 内占用地址。峰值复算将租约 extent 拆为 live 与 holes 加入原有分项，保留独立诊断字段，避免总量重复相加。
- 同步 docs/execution-search.md。统一执行专项测试 5 项通过。

## 2026-12-28 · v2.15.4（开发中）

- **补齐投机和开放 PD 的能力证据**。从各运行种子的验证路径统计验证行、接受与丢弃数。开放 PD 在返回前保存各跳传输字节。实际发生非零工作后才补充 `speculation` 与 `paths` 能力，供认证搜索筛选。
- 同步 docs/execution-search.md。统一执行专项测试 4 项通过。

## 2026-12-28 · v2.15.3（开发中）

- **消除 LoRA 静默误配**。旧版 `adapters[].requests` 按输入顺序分配互不重叠的请求，余下请求使用基座。多个适配器缺少计数时需逐请求指定 adapter。每组增量 FLOPs 为 2 × 实际行数 × rank × (输入维度 + 输出维度) × 副本数。
- 同步 docs/execution-search.md。统一执行专项测试 3 项通过。

## 2026-12-28 · v2.15.2（开发中）

- **修复 Agent 的输入绑定**。Agent 按生成的副本、循环和模板 ID 绑定辅助输入，只有提交的批次写入 `metrics.inputs.events`。首图插入行数按合并后的二维块向上取整，LoRA 使用每轮实际 query 行。
- 同步 docs/execution-search.md。统一执行专项测试 2 项通过。

## 2026-12-28 · v2.15.1（开发中）

- **区分启用、执行、收费和核验**。保留 `required`，在 `certify.evidence` 传入如 `[{"capability":"launch","level":"charged","request":"one"}]`。需开启 ledger 和追踪，建议使用 contract。按已提交批次、阶段、种子、Worker 和请求过滤正工作量，observed 包括影子事件，checked 另要求整条路径契约通过。缺少证据保守拒绝，批内共享耗时不逐请求累加。
- 同步 docs/execution-search.md。统一执行专项测试 1 项通过。

## 2026-12-28 · v2.15.0（开发中）

- **冻结跨路径契约和兼容基线**。接入 `integrated.contract` 与认证搜索，独立核对请求、提交、资源分段、逐核归属、显存、种子与吞吐。还原每条路径的端到端时钟。
- 修正静态 CUDA、排空 PP 微批时钟、跨秩峰值、缓存归因、投机短序列、上下文与输出截断计数以及候选覆盖的自动依赖。在旧版动态批次上用稳定求和消除 Python 3.10 零开销 CUDA 轮级仲裁的时钟差。
- 补齐可复跑的八路径矩阵、参数清单、正负对照和 B200 两套交互网格，为命令行提供计价与认证配置，支持网页离线检索。
- 更新 docs/acceptance.md 和专项测试。全量 696 项 unittest、Ruff F 和严格文档构建通过。独立通过 v2.8.28 原始 583 项回归。
- 复算 H100/B200 320 组和异长请求 120 组，其中分别 68 和 12 组按预期拒绝。八路径共 384 组，326 组通过契约、8 组旧 API 对照、50 组受限。
- 两套 B200 网格各 128 点，默认计价与原表的准入和五项保存数值一致。显式开启算子与分段流水后四个候选因 TTFT 超限被淘汰，硬件感知 BF16、NVFP4 的最大达标并发从 7、15 变为 5、14。
- 独立安装 wheel 后，Python 3.10 与 3.12 分别通过全部 696 项测试。验证命令行、12 段章节示例、两种页面宽度与离线全文检索，复核离线站点 87 个 HTML 页面的 8,907 个本地链接。

## 2026-12-28 · v2.14.2（开发中）

- **带误差边界的分层筛选与灵敏度**。加入可复查的安全剪枝、未决候选及容量上下界，临界批量逐位置精算。通过五类参数扫描报告离散排名翻转区间和稳健 Pareto，随机小网格与穷举逐项一致。
- 更新 docs/decision-search.md 和专项测试。全量 674 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.14.1（开发中）

- **分开压力种子、选型种子和盲测**。分隔选型、压力及独立盲测种子，冻结第一名后复核各场景与配对参考。报告全轨迹抽样区间、有效样本量、窗口积压、丢弃和排空，不将盲测结果回写到选型。
- 更新 docs/decision-search.md 和专项测试。全量 668 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.14.0（开发中）

- **统一搜索、能耗与成本分母**。四个搜索入口可选共用同一候选评估，按卡型、角色和状态积分功率及价格。区分库存与租期、有效任务与有效输出，计入 Draft 启停和工具费，缺失参数保留未知。
- 更新 docs/decision-search.md 和专项测试。全量 662 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.13.4（开发中）

- **用同一计价模型复核异构弹性策略**。为异构 P/D 和 MPC 角色池增加同一事件模型的因果回放，按租户缺口、任务失败、排队、P99 和卡时选择扩缩、角色及分块。额外穷举审计只报告后悔值，不改变入围者。
- 更新 docs/service-paths.md 和专项测试。全量 655 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.13.3（开发中）

- **统一前缀、KV、GDN 快照和动态布局**。统一普通流量和分层 PD 的前缀身份、KV 物理页与 GDN 状态快照，按合法边界保存恢复和选择回读或重算，校验逐层异构重分片、DP 迁移和引用释放。
- 更新 docs/service-paths.md 和专项测试。全量 650 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.13.2（开发中）

- **将投机路径接到 PD 和共享前缀**。将本地与独立 Draft、稀疏树验证和逐请求接受路径接入 PD 与共享前缀引擎，按真实候选工作量选树型，计入独立卡数与双向竞争。验证全收全拒、剪枝、取消、跨池与前缀守恒。
- 更新 docs/service-paths.md 和专项测试。全量 645 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.13.1（开发中）

- **明确采样反馈和客户端交付的依赖**。同步采样、Top-k/Top-p、跨卡反馈进入实际内核和账本。异步反分词、分组交付、输出背压与超时取消接入单批、持续合批及 PD 时钟，阻止重复收费及取消请求通过认证。
- 更新 docs/service-paths.md 和专项测试。全量 640 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.13.0（开发中）

- **视觉、LoRA 与混合层进入动态批次**。动态请求接入视觉编码与投影、LoRA 分组计算和 LRU 驻留、外部编码器及交叉注意力。缓存身份隔离适配器与图像，核对静态与动态、混合 GDN/GQA、PD 两端加载和纯文本退化。
- 更新 docs/service-paths.md 和专项测试。全量 637 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.12.2（开发中）

- **让所有传输共享一套物理资源**。为 TP、PP、CP、EP、PD、Draft、导入、迁移、缓存分配共享有向链路。区分有效载荷和逐跳服务字节，验证分离与共享瓶颈、端口上限、跨层传输和双向缓存。
- 更新 docs/event-resources.md 和专项测试。全量 633 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.12.1（开发中）

- **让显存生命周期影响调度**。按实体张量生产、最后读取与异步释放重放连续空间。静态预测并列给出终态预留和同时驻留两套峰值，流式候选遇到临时不足等待释放后重试。验证别名、碎片、取消、Graph Pool 与迁移源页。
- 更新 docs/event-resources.md 和专项测试。全量 629 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.12.0（开发中）

- **把关键路径拓展到跨轮、跨 Stage 资源竞争**。在通用 Planner 增加 `integrated.timeline`，统一流式 PP、逐内核 SM/端口、CUDA Graph、DMA、回滚和提交。候选试排使用独立队列，验证串行、全重叠、三段共享、异卡隔离和 PP1 退化。
- 更新 docs/event-resources.md 和专项测试。全量 625 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.11.2（开发中）

- **让真实路由决策驱动专家、权重和通信**。让有序偏好与容量、专家副本、改派、Grouped GEMM、传输和热权重共用实际分派表，核对逐层工作量与静态动态一致性。
- 更新 docs/operator-ledger.md 和专项测试。全量 621 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.11.1（开发中）

- **统一 Attention、稀疏验证和精度转换的访问**。统一页映射、分片 KV、树索引、DSA 访存及低精度区域取整，显式累加器溢写影响 HBM 和激活峰值。
- 更新 docs/operator-ledger.md 和专项测试。全量 619 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.11.0（开发中）

- **拆开 GDN、Gated GQA 与向量归约**。拆分 GDN 块内乘法、三角求解、状态读写与逐 Token 递推，接入 Norm、RoPE、门控、Softmax 的归约和 SFU 服务。
- 更新 docs/operator-ledger.md 和专项测试。全量 615 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.10.2（开发中）

- **联合选择融合、重算、Tile 与 CTA**。联合枚举融合、重算和驻留 Tile，支持 GDN 多输出投影，最终启动边界驱动 CTA 汇总与图签名。
- 更新 docs/kernel-choice.md 和专项测试。全量 612 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.10.1（开发中）

- **把多级搬运和发射限制放入 Tile 选择**。用有限异步队列、异长尾块与各级服务时钟为候选定价，补充 SFU 未约束标识、闭式退化和手排对照。
- 更新 docs/kernel-choice.md 和专项测试。全量 609 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.10.0（开发中）

- **把访存事务和缓存状态跨轮传递**。引入按卡提交的跨轮 L2、稳态预热、快照恢复和写回账本，动态选块和跨实例预览不再污染缓存。
- 更新 docs/kernel-choice.md 和专项测试。全量 606 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.9.2（开发中）

- **记录一次执行的事件与归属**。建立提交内核与请求时钟的分层事件记录，提供只读估算和参与计价两种模式，校验归属、重复 ID 及关键路径。
- 更新 docs/work-graph.md 和专项测试。全量 603 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.9.1（开发中）

- **自动生成张量和状态依赖**。从融合后核序自动生成带版本的张量依赖与存储表，独立量化元数据参与事务取整，别名和跨层消费约束阶段激活峰值。
- 更新 docs/work-graph.md 和专项测试。全量 601 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.9.0（开发中）

- **解析完整的计价策略**。为预测、嵌套 Worker 和候选场景记录设备、精度、计价来源、时钟与生效项，支持 required 硬约束并保持旧签名。
- 更新 docs/work-graph.md 和专项测试。全量 599 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.8.35（开发中）

- **区分服务达标与工作量等价**。增加等量工作、丢弃、改派、截断、降级及实际校验覆盖门槛，独立核对平均 TPOT、最大 ITL 与无样本。
- 更新 docs/decisions.md 和专项测试。全量 596 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.8.34（开发中）

- **让不排空 PP 主动选择满足双约束的分块**。为不排空流水加入双期限试排、在途解码占用、候选超限诊断和仅提交时抽样。PP1、PP2 双请求和无解反例通过。
- 更新 docs/decisions.md 和专项测试。全量 593 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.8.33（开发中）

- **用重新定价后的窗口计算重叠**。用融合、事务及资源预留后的最终窗口重算专家流水和 Ring 重叠，逐块校验共享网络引擎和隐藏时间上限。
- 更新 docs/decisions.md 和专项测试。全量 591 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.8.32（开发中）

- **对齐 Grouped MoE 的通信账单**。修复完全隐藏和分块交换的明细缺失，逐流核验方向、端点和全网字节，保持原耗时。
- 更新 docs/decisions.md 和专项测试。全量 590 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.8.31（开发中）

- **先检查 Tile 可行性，再定价**。将 K Tile、实际缓冲级数和 CTA 驻留纳入普通与分组 GEMM 可行性，12 KiB 预算下能回退到 16×64×32。
- 更新 docs/decisions.md 和专项测试。全量 589 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.8.30（开发中）

- **所有扩展共用最终显存判定**。寿命扩展复用物理显存重计与用户容量上限。补充恰好占满、一页越界、空扩展与对齐回归。
- 更新 docs/decisions.md 和专项测试。全量 587 项 unittest、Ruff F 和严格文档构建通过。

## 2026-12-28 · v2.8.29（开发中）

- **锁定开放流量的外层 SLO**。修复覆盖候选或场景后放宽外层预算的问题。普通流量与 PD 共用合并后的目标，记录各场景阈值和种子分母。
- 更新 docs/decisions.md 和专项测试。全量 585 项 unittest、Ruff F 和严格文档构建通过。同时移除拓扑测试中未使用的导入。

## 2026-12-27 · v2.8.28（开发中）

- **精细计价开关与同精度搜索对照**。修复 certify 顶层显式关闭后仍然自动启用的问题，保留省略参数时的默认值与逐候选覆盖。补充 CLI、静态、闭环、场景隔离与 NVFP4 临界点回归。单卡 B200 在并发 26 至 29 中，原模型选 27，精细模型选 28。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 583 项 unittest 回归通过。

## 2026-12-27 · v2.8.27（开发中）

- **B200 双约束交互图与跨设备回归**。新增 64 档闭环理论数据、CSV 导出、交互式达标筛选和边界手算说明。额外检查 320 组跨设备配置，252 组有效、68 组按预期拒绝。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 579 项 unittest 回归通过。

## 2026-12-27 · v2.8.26（开发中）

- **流水与投机解码的 GPU 卡时守恒**。闭环 capacity 和弹性开放流量按 DP、PP 与 Draft 工作组的占用并集计算能耗，独立提案池不按所有实例放大单个 Worker 的计算时间。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 577 项 unittest 回归通过。

## 2026-12-27 · v2.8.25（开发中）

- **单请求、逐场景搜索与可复算示例**。补充 examples/planner/integrated.py、文档快速入口和公式渲染。逐一运行 6 段 Python 示例，五种精度均复核 1023 个解码间隔，严格构建通过。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 575 项 unittest 回归通过。

## 2026-12-27 · v2.8.24（开发中）

- **有界轨迹保留与确定性复核**。certify.keep 只限制完整结果的驻留与返回，所有网格点照常打分，事后因区间或 Pareto 约束重新入围的方案按相同输入重放核对。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 574 项 unittest 回归通过。

## 2026-12-27 · v2.8.23（开发中）

- **从分项变化还原 TTFT、TPOT 与实际计费时间**。analyze 给出分阶段的基础值、七项带符号的耗时变化和额外调度项，支持按种子和轮次类型累计，纳入严格检查。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 572 项 unittest 回归通过。

## 2026-12-27 · v2.8.22（开发中）

- **微批请求时钟与逐种子峰值**。certify 按 PP 微批权重、投机路径或客户端收包时间检查逐请求 TTFT 和 TPOT。开放弹性搜索记录每种子本地峰值，整体仍取最大。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 569 项 unittest 回归通过。

## 2026-12-27 · v2.8.21（开发中）

- **异构精度候选隔离与搜索日志导出**。certify、capacity 和 refinement 遇到设备缺少已知计算精度时分别淘汰相应候选。导出所有候选的 JSON 日志，即使没有幸存者也保留诊断。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 566 项 unittest 回归通过。

## 2026-12-27 · v2.8.20（开发中）

- **区分 Split-KV 元数据与矩阵维度**。修复 MLA、DSA 在 CP 与 Split-KV 嵌套下的事务计算和流水线选择，跨 DP 资源仲裁不重复计入 CTA 检查点。额外交叉复核 112 组原支持组合。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 564 项 unittest 回归通过。

## 2026-12-27 · v2.8.19（开发中）

- **跨池、前缀与任务级联合搜索**。certify 支持 P/D 库存、闭环并发、开放流量、前缀缓存和多种子 Agent，按节点和任务区分约束并计入工具费用。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 562 项 unittest 回归通过。

## 2026-12-27 · v2.8.18（开发中）

- **端到端账单复核与请求守恒**。严格模式核对逐核时间、HBM 事务、分支、显存、交付与窗口吞吐，支持取消请求。跨 DP 迁移按融合和缓存后的 HBM 服务量竞争。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 559 项 unittest 回归通过。

## 2026-12-27 · v2.8.17（开发中）

- **PD、前缀复用与 Agent 客户端事件**。输入与输出队列接入跨池事件循环，按客户端末 Token 释放用户并发和触发后继，GPU 先行回收，开放窗口统计实际交付。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 556 项 unittest 回归通过。

## 2026-12-27 · v2.8.16（开发中）

- **跨池端口与计算通信联合仲裁**。PD 逐流按各端负载分摊 GPU 和节点端口，跨池 KV 与正在执行的集合通信共同限速。HBM、端口预留、启动和重叠接入原有事件时钟。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 553 项 unittest 回归通过。

## 2026-12-27 · v2.8.15（开发中）

- **逐位置投机验证与多预测头分组矩阵**。按每个活跃预测头的实际节点数执行分组 GEMM，覆盖静态、独立微批与连续流水。精确模式按可达历史位置验证，按阶段统计 MTP 或 Draft 库存和验证空间。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 551 项 unittest 回归通过。

## 2026-12-27 · v2.8.14（开发中）

- **视觉、LoRA 与辅助模型的逐核计价**。视觉投影、双向注意力和 LoRA 两次矩阵运算使用相同的事务、硬件 Tile、缓冲与预留约束。追加资源后重新分配，统一辅助模型精确间隔及 PD 图池的显存上限。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 548 项 unittest 回归通过。

## 2026-12-27 · v2.8.13（开发中）

- **同轨迹配对比较与区间约束**。按完整流量种子重采样，保留请求相关性。按相同并行布局、批量、QPS 与分块配对参考方案，统计绝对量及差值。上下界约束进入可行集和 Pareto 筛选。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 546 项 unittest 回归通过。

## 2026-12-27 · v2.8.12（开发中）

- **逐位置复核的模板复用与隔离**。同一次前向按等价层模板聚合服务量，普通连续批次按完整 Lane 形状复用价格。保留逐位置 KV 长度、逐轮调度和逐请求到达。三组模型分别与完整轨迹核对。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 543 项 unittest 回归通过。

## 2026-12-27 · v2.8.11（开发中）

- **有限候选集逐场景复核**。通用搜索新增 certify 和 CLI JSON 配置。逐一复核布局、批次、分块、量化与精细策略，按场景最差值排序，保留库存、显存、SLO 和稳定性拒绝记录，提供 Pareto 标记。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 541 项 unittest 回归通过。

## 2026-12-27 · v2.8.10（开发中）

- **开放流量下的动态前缀、路由与显存竞争**。每个 DP/EP 端点独立维护按页划分的前缀树，支持多租户共享、冷缩容失效、先写后读、引用保护与 LRU 叶淘汰。逐阶段计入快照、读写和可用页约束。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 538 项 unittest 回归通过。

## 2026-12-27 · v2.8.9（开发中）

- **开放流量、弹性副本与投机流水**。把租户准入、共享存储加载、扩缩容、动态 PP、逐请求投机验证、协作取消、CPU 队列和 SLO 统一到开放事件回放。搜索检查独立 Draft 库存，按种子核算总卡时。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 535 项 unittest 回归通过。

## 2026-12-27 · v2.8.8（开发中）

- **客户端排队与闭环反馈**。按输入链路、CPU、GPU、逐 Token 输出 CPU 和回传链路重放。闭环并发槽在客户端收齐后释放。更新逐请求 SLO、精确 Decode 间隔与容量搜索。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 531 项 unittest 回归通过。

## 2026-12-27 · v2.8.7（开发中）

- **物理显存与逐轮准入**。对齐权重、KV、激活、预留、图池和检查点，按异步引用及首个适配空洞检查临时块的地址上界。贯穿静态、动态候选、迁移目的端及 CUDA Graph 试排。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 527 项 unittest 回归通过。

## 2026-12-27 · v2.8.6（开发中）

- **集合通信与物理链路竞争**。按 TP、CP、EP、PP 的实际步长生成分轮有向流，为 Ring、Tree、分层归约和 MoE 路由计价。保留 Ring 隐藏与专家流水，搜索使用替换后的通信时间。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 524 项 unittest 回归通过。

## 2026-12-27 · v2.8.5（开发中）

- **从逐层依赖自动生成并发事件**。GDN、MLA 和 DSA 的独立投影共用最大最小公平仲裁，资源约束和汇合等待直接参与阶段时钟。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 520 项 unittest 回归通过。

## 2026-12-27 · v2.8.4（开发中）

- **把 Tile 搬运、填充和排空接入 GEMM**。每个矩阵采用实际 Tile 与修正后的 HBM 服务量计算内循环，显式约束缓冲容量、发射吞吐及存储尾部。与逐块事件递推做独立对照。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 518 项 unittest 回归通过。

## 2026-12-27 · v2.8.3（开发中）

- **事务对齐与有界缓存复用**。在实际层序上按物理阶段分别模拟缓存，区分可复用中间量、权重与私有数据。事务量与命中量回写 HBM 服务时间和调度资源。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 515 项 unittest 回归通过。

## 2026-12-27 · v2.8.2（开发中）

- **自动识别张量与融合候选**。从真实阶段程序提取局部张量边，按寄存器与共享内存可行性选融合，直接更新 CUDA 提交数、TTFT、TPOT 及搜索约束。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 512 项 unittest 回归通过。

## 2026-12-27 · v2.8.1（开发中）

- **编译阶段统一计价**。新增隔离的 integrated 策略，按真实模型顺序展开每次前向，阶段结果进入静态、连续批次、PP、服务回放、SLO 和搜索。保留旧签名和默认数值。
- 同步 docs/integrated.md 与专项测试，Ruff F 类和全量 509 项 unittest 回归通过。

## 2026-12-27 · v2.8.0（开发中）

- **联合验收**。修复非均匀 PP 在 CUDA 程序展开与外部 KV 导入时的阶段归属，逐层投影临界行数采用本地 TP 几何。四层 PP2 按 1+3 切分，8 个 KV 位置共 4096 字节，目标两卡分别接收 1024 与 3072 字节。
- 19 版分别通过专项及全量回归，最终 506 项通过。隔离安装 wheel 后另跑历史架构与本轮专项共 32 项，示例和 CLI 帮助通过。Ruff F 类、MkDocs 严格构建、折叠菜单与 19 个版本章节检查通过。
- 增补 examples/planner/theory_v2.py 使用说明与 B200 理论对照。Qwen3.8-27B 单卡 8192 输入、1024 输出，五种量化路径各跑并发 1、2，每档请求数为并发的 10 倍。仅验证该网格内的理论结果。

- **跨模块守恒、版本差异和交互分析**。`theory={'interactions':{'axes':{'batch':[1,2],'output':[2,8]}},'verification':{'strict':True}}` 逐组合复算，返回全网格以及每对轴的首两级差分 f11 − f10 − f01 + f00，其余轴固定首级。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.7.1（开发中）

- **状态能耗、成本与容量联合搜索**。`search(m,1,batches=[1,2],max_ttft_ms=2000,max_tpot_ms=30,capacity={'watts':{'idle':80,'loading':200,'busy':600},'hourly':3,'log':log})` 默认每档 10 倍并发请求，闭环按逐请求平均 TPOT 筛选。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.7.0（开发中）

- **解析剪枝与逐步复核**。`search(m, 4, batches=[1,2], refinement={'variants':[{'dtype':'bf16'},{'dtype':'fp8'}],'top':4,'log':log})` 用卡数、分片约束、Embedding 加预留显存下界剪枝，静态中点计价排序，入围方案逐位置回放再做 SLO 筛选。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.6.2（开发中）

- **CPU 排队与客户端延迟**。`theory={'host':{'workers':2,'tokenize_us':1,'schedule_us':5,'sample_us':2,'detokenize_us':1,'bytes_per_token':4,'mbps':100}}` 按网络到达顺序排 CPU，连续请求用 CPU 完成时刻重新执行 Planner，静态同步批等待最后一条输入。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.6.1（开发中）

- **开放到达与投机流水回放**。`theory={'stream':{'traffic':cfg,'speculation':{'k':2,'acceptance':0.6},'cached_tokens':8,'timeout_ms':10}}` 使用 TrafficConfig 的到达和租户优先级，固定 GPU 池，按种子联动树路径、动态 PP、预热 KV 和按需重计算。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.6.0（开发中）

- **逐层模型贯通开放流量与 PD**。`experiment={'architecture':{'layers':specs}}` 可结合 traffic、pd、prefix_cache 和 agent 的现有合法配置。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.5.1（开发中）

- **跨池链路与计算联合仲裁**。`theory` 同时配置 collective 和 `mesh={'per_node':4,'nic_gbs':100,'flows':[{'id':'kv','kind':'pd','src':0,'dst':5,'bytes':4096}]}`，将通信轮次和附加流放在同一时间线上，不再加上 collective.ms。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.5.0（开发中）

- **集合通信逐轮展开**。`theory={'collective':{'size':1048576,'ranks':8,'per_node':4,'choose':True}}` 默认 TP 组，size 为一份完整张量字节数，连续可分。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.4.1（开发中）

- **逐卡分配、异步释放与碎片定位**。`theory={'arena':{'page':256,'allocations':[{'gpu':0,'storage':'kv','bytes':350,'start':0,'end':1,'delay_ms':0.2}]}}` 按页取整，首次适配、释放后合并空洞，不搬移。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.4.0（开发中）

- **统一事件与关键路径回放**。`theory={'events':{'phase':'prefill'}}` 默认使用 CUDA program 或静态分项，连续回放按轮内算子比例分配轮时长，流式 PP 保留阶段起止约束。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.3.1（开发中）

- **视觉、LoRA 与 Draft 分阶段驻留**。`experiment={'multimodal':{'vision':vision,'adapters':adapters,'draft':{'model':small,'stage':1}}}` 支持静态 PP。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.3.0（开发中）

- **张量分支与非均匀 PP**。`predict(..., pp_depths=[1,3])` 实际修改四层 PP2 的阶段归属和显存，静态与连续请求可用。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.2.1（开发中）

- **异步搬运与多缓冲流水**。`theory={'buffering':{'tiles':8,'buffers':2,'load_bytes':4096,'flops':65536}}` 每块搬运等待上次搬运及同槽前块计算结束，计算等待数据就绪及前块计算结束。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.2.0（开发中）

- **访存事务与跨内核 L2 复用**。`theory={'transactions':{'line':128,'l2_bytes':256,'accesses':[{'tensor':'kv','indices':[0,64,1],'width':2}]}}` 以元素下标生成地址，每 warp 合并同一行。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.1.1（开发中）

- **融合与重计算搜索**。`theory` 同时传 `tensors` 和 `fusion={'max_group':3,'launch_us':1}`，按连续区间动态规划最小串行时间。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.1.0（开发中）

- **张量布局与算子资源清单**。`theory={'tensors':{'seq':32}}` 展开本地 Transformer 层的逻辑工作量，decode 的 seq 为含当前位置的长度。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.0.3（开发中）

- **Planner 组合能力探测**。`predict` 和 `search` 新增可选 `theory` 映射，分析结果写入静态 `extensions['theory']` 或动态 `metrics['theory']`，默认不改原预测和排序。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.0.2（开发中）

- **审计覆盖与指标分母**。`token_slo={}` 返回 TTFT 的请求数、平均 TPOT 的多 token 请求数及 ITL 间隔数。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.0.1（开发中）

- **逐层参数与缓存统计**。`analyze` 按编译后的每层几何在单逻辑副本上统计权重，分开列出本地各级驻留、存储和 KV。
- 更新 docs/theory-v2.md 和专项用例，专项与全量 unittest 回归通过。

## 2026-12-27 · v2.0.0（开发中）

- v1.21.0 至 v2.0.0 逐版测试完成。最终全量 486 项通过。仓库外隔离安装 wheel 后另跑 12 项架构测试、八模块示例及 CLI 帮助，均通过。MkDocs 严格构建与浏览器侧栏折叠、九个版本章节检查通过。
- **统一编译与历史迁移完成**。统一静态与动态计价编译器、内存记录与模块入口，迁移剩余理论函数和 CLI。增加旧模块导入、职责边界和六组数值兼容测试，更新源码链接及八模块示例。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.28.0（开发中）

- **Validation 解析对照、守恒与逐种子审计**。迁移解析对照、指标、敏感性和缩放分析，增加所有种子可选检查，覆盖静态、连续及多种子路径。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.27.0（开发中）

- **Planner 部署搜索、SLO 与成本前沿**。拆分预测、优化器和实验入口，增加连续请求及独立 Draft 的全库存成本与 Pareto 比较，验证约束淘汰。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.26.0（开发中）

- **Serving 请求路由与缓存管理**。迁移连续批处理、缓存、PD、流量及 Agent 模块，抽取场景分派接口。验证原始请求类型和五条入口。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.25.0（开发中）

- **Distributed 布局与物理网络**。迁移并行度、网络、布局与上下文计算，抽取各布局共享的形状及节点对齐检查。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.24.0（开发中）

- **Model 统一层描述与图生成**。迁移模型配置、混合层编译、多模态和静态投机路径。Planner 和执行展开共用层序、模板及 PP 切分。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.23.0（开发中）

- **Execution Engine 统一内核、资源和内存**。迁移 CUDA、流水、生命周期和私有池，消除重复仲裁实现。验证分叉汇合关键路径和串行图时间守恒。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.22.0（开发中）

- **Operators 算子注册与形状推导**。迁移算子族、混合层内核与精度模型。登记常用叶子算子的形状和成本，覆盖分组、Decode 和投影。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.21.0（开发中）

- **Hardware 统一资源接口**。迁移设备、系统、执行配置及驻留模型。保存重构前 99 个公开符号和六组预测基线。
- 已通过 v1.20.40 API 和数值基线、架构回归及专项测试。见 docs/architecture.md。

## 2026-12-27 · v1.20.40（开发中）

- v1.20.35 至 v1.20.40 逐版专项测试通过 64、65、66、67、68、69 项。全量通过 474 项 unittest，新增模块与示例已检查 Ruff，安装后八个包可导入。已跑通架构页的审计及单因素扫描，代表轨迹检查 1413 段。MkDocs 严格构建及浏览器侧栏和架构表检查通过。
- **八模块架构与验证入口**。迁移硬件基础类型、算子、Draft、DMA、资源仲裁、调度、Planner 与验证统计，保留原有 Python 导入。新增 audit 和 sensitivity，并测试错误轨迹拦截。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.39（开发中）

- **非均匀树、逐节点条件概率与动态选树**。模型层新增非均匀树及逐节点路径采样，联动远端池、临时 KV、动态宽深与稀疏验证。测试互斥概率、期望提交量及限额。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.38（开发中）

- **长度相关性、非平稳到达和跨请求相关性**。建立 Serving 工作负载模块，接入 Gaussian Copula、请求间 AR(1) 和变速泊松到达，覆盖相关性端点和跨零流量区间。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.37（开发中）

- **逐 Kernel 动态公平仲裁**。新增执行引擎内核边界扫描，按实际 HBM 与端口需求仲裁，验证目标及共置 Draft 的逐段服务守恒。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.36（开发中）

- **树形验证与 CP、MLA、DSA 及 Tile**。按 Hardware、Operators 和 Distributed 分离 Tile、注意力与分片模型。验证 CP、PCP、MLA 和 DSA 两层算例。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.35（开发中）

- **Draft 跨池竞争、弹性与动态 KV**。接入共享链路预约、启动及空闲回收、动态页与显存峰值，测试双 worker 竞争及容量边界。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.34（开发中）

- v1.20.30 至 v1.20.34 各版专项测试分别通过 58、59、61、62、63 项。全量通过 468 项 unittest，扩展模块、专项测试和六卡示例通过 Ruff。另用 10 个种子逐段检查带宽守恒、流水依赖和输出数量。已校验本地安装版本、MkDocs 严格构建、浏览器侧栏和五版章节。
- **树宽与逐层接受率关联**。引入均衡分支与相关成功概率的混合模型、条件接受率和期望提交量。新增六卡全链路联合示例，验证边界、搜索与无效相关系数。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.33（开发中）

- **随机请求数与输入输出长度联合抽样**。接入随机请求数量、长尾及经验长度抽样，修正可变 token 总量的吞吐和配对 bootstrap，并验证搜索复现与单 token 边界。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.32（开发中）

- **DMA 与计算共同参与动态公平仲裁**。新增 joint 策略和逐级完成依赖，计算与 DMA 共同降速及恢复。覆盖精确时间算例和联合流水回归。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.31（开发中）

- **树形稀疏验证 Kernel**。接入祖先链稀疏算子与索引开销，逐项校验 FLOPs、HBM、页数与搜索。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.30（开发中）

- **独立 Draft GPU 池**。实现异构独立提议池、亲和路由、增量传输及总 GPU 库存约束，验证两池时间和卡数。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.29（开发中）

- v1.20.26 至 v1.20.29 各版累计专项测试分别通过 52、53、55、57 项。全量 462 项 unittest 通过，扩展模块、专项测试与联合示例通过 Ruff。已验证本地安装版本、MkDocs 严格构建和浏览器侧栏导航。五种子联合示例复跑共输出 420 个 token。
- **请求到达与投机接受路径联合 Monte Carlo**。新增泊松、突发、等间隔和经验间隔重采样，按种子复跑独立 Draft、树形验证、PP 及公平 DMA。覆盖随机流隔离、回放、搜索一致性及无效配置。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.28（开发中）

- **多 DMA 引擎动态最大最小公平仲裁**。新增事件驱动公平分配、异步导入及命令行配置。验证晚到复制的降速与恢复、阶段带宽守恒、消费依赖和跨副本迁移。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.27（开发中）

- **树形提议与动态验证**。独立 Draft 和预测头支持分层宽度，按完整层裁剪并核算验证工作量、临时 KV、可见对数及回滚。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.26（开发中）

- **独立 Draft 与动态 PP**。新增末级共置的独立 Draft，复用 Planner 逐步计算生成及历史补齐开销，验证回滚、显存、词表和搜索。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.25（开发中）

- 整体验证通过 456 项 unittest（含 51 项扩展专项），扩展目录、专项测试和新示例通过 Ruff。已复跑五种子示例、校验本地包版本、MkDocs 严格构建及浏览器左侧折叠菜单和六版章节。
- **动态多种子联合仿真与搜索**。汇总每个种子的 DMA、投机、显存和抢占指标，按全部请求和区间重算 SLO，新增 CLI --kv-lookahead 和 examples/serving/streaming_speculation.py。覆盖动态到达、外部导入、搜索过滤、复现性与单 token 边界。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.24（开发中）

- **逐请求投机与动态流水共用事件时钟**。单级 Continuous Batching 与多级不排空 PP 共用 Draft、Verify、回滚和补位事件，接入按需页、末级权重、带宽及逐请求随机流。覆盖全接受、全拒绝、未知长度及搜索。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.23（开发中）

- **逐请求投机的多种子重复仿真**。加入配对随机种子、总体吞吐、逐种子 SLO、可复核的代表路径和 bootstrap 区间。验证复现、区间、拒绝重复种子及搜索过滤。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.22（开发中）

- **未知输出长度的逐页预留与按需扩展**。验证 128 行初始预测、8 入 5 出、6 个双行页的按需通过与新增一行后的真实容量拒绝。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.21（开发中）

- **外部 KV、运行中迁移与 PP 计算共享带宽**。统一外部导入、迁移与计算的资源预留，验证容量守恒、争用停顿及引擎与带宽模式的搜索。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.20（开发中）

- **多 DMA 引擎共享导入和迁移队列**。验证引擎数与流数分别限流、双迁移在途以及复制墙钟时间和传输量。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.19（开发中）

- 组合回归通过 42 项扩展测试、447 项全量测试和扩展代码检查。常驻背景与前景 Prefill 同轮时纳入 mixed_max_ms 约束，流水结束后不再申请下一步背景资源。文档通过严格构建，浏览器已核对左侧折叠菜单及本轮八节内容。

- **连续前景、常驻背景与外部 KV 同时执行**。补齐连续请求和背景 Decode 同时启用时的依赖、页与 token 预算，增加端到端示例并验证跨版本组合。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.18（开发中）

- **异构逐层 KV 导入与流水 DMA**。验证 GQA 与 GDN 混合层在源 TP2、目的 CP2/PP2 下的 KV 和状态字节守恒，覆盖背景批次、连续回放、流水及搜索。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.17（开发中）

- **逐层 Prefill 与背景 Decode 联合计费**。验证背景在 Prefill 中途或 Decode 期间退出时的页表、合并吞吐，以及 Qwen3.8-27B 逐层状态与原生对照。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.16（开发中）

- **逐层架构接入 Continuous Batching**。验证普通层与原生连续回放退化一致，混合 Dense/MoE 逐层分派守恒及 CP2/PP2/EP2、Graph 私有池联合搜索。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.15（开发中）

- **投机微批内逐请求接受、回滚与退出**。增加 request_paths 和异形合批，验证逐请求提交时刻、提前退出、搜索和整批吞吐。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.14（开发中）

- **不排空流水中的跨 EP 与 DP 迁移**。增加跨副本统一事件推进、最小负载放置和迁移冷却。验证 EP 与 DP 复制字节、所有权时间边界及高成本拒绝。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.13（开发中）

- **不排空流水的安全抢占与重计算**。支持预测增长引发的页压力和优先级抢占，验证重放不重复生成、页上限和在途安全。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.12（开发中）

- **不排空流水的在线预测与 CP 选择**。引入跨副本事件时钟，按完成历史更新长度并联合选择 CP 与分块。验证相同已知历史下改变未来输出长度不影响首次决策。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.11（开发中）

- 组合验证通过 33 项扩展测试和 438 项全量测试。补充闭环补位、显存相差 1 字节的搜索边界、Qwen3.8-27B 混合层私有池核算。MTP 预测头直接使用末段队列，逐层捕获时仅末层承担最终投影。补充阶段和逐层工作区口径差异。

- **逐层架构联合 CP、Grouped MoE 与 Graph 私有池**。逐提交、逐阶段计算私有和共享图池，验证重放不重复分配、关池退化、异构阶段差异和八卡 Planner 搜索。补充三个可执行算例。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.10（开发中）

- **逐层 Grouped MoE 与 CP 联合计费**。分离异构层的专家成本与工作区，验证 CP2/PP2/EP2 下 NVFP4、Top-1 与 Top-2 的分派守恒和原生退化。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.9（开发中）

- **逐层架构与 CP、PCP、DCP**。开放自定义层的上下文分片和分块注意力，验证 CP、PCP/DCP、GDN 交接与 DSA + Split-KV 的原生对照。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.8（开发中）

- **投机解码各微批独立接受路径**。加入独立历史、确定性轨迹、分种子采样与共享阶段队列，验证 7 轮与 3 轮分叉、回滚守恒和完整输出吞吐。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.7（开发中）

- **不排空的 PP 连续调度**。增加事件驱动流水、在途页预留和逐请求回依赖。验证延迟到达、阶段互斥、单请求退化、容量拒绝与 EP 私有池。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.6（开发中）

- 组合复核通过 25 项扩展测试和 430 项全量测试。额外验证 Prefix 与 Agent 分支注入每轮 1 ms 后的时间增量分别为 3 和 4 ms。MkDocs 严格构建和折叠菜单导航通过，示例 spec-pp.json 复现两级接受率和块命中数。

- **从理论输入推导接受率、命中率与能耗区间**。从条件概率和前缀历史推导静态输入，加入功耗上下界、单位功耗系数和 PP 投机联合示例。验证拒绝非法概率、LRU 淘汰、单点等价和区间端点。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.5（开发中）

- **逐层架构原生计费与并行量化**。改用原生算子计费，补齐量化元数据、KV、状态和工作区。验证与标准层退化一致，并覆盖 TP2/PP2/EP2 搜索。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.4（开发中）

- **PP 与投机解码共用验证时钟**。覆盖接受率 0、0.6、1，验证单微批退化、不同微批宽度与输出长度 1。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.3（开发中）

- **连续流水逐微批提交与 EP 屏障**。新增逐微批可见时刻、各 EP 源重定价和阶段同步，验证五请求不等长尾批、专家分配守恒与 CUDA Graph。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.2（开发中）

- **动态批次执行依赖图**。按实际轮次和 EP rank 重算依赖图，覆盖连续、PD 及开放流量的计时回归。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.1（开发中）

- 完成跨版本组合验证。连续批处理支持按轮拆分 TP/PP 微批，按末微批完成时间统一提交。增加逐种子 Token SLO，修正整段发送时的零间隔，拦截重复替换算子。
- 增加 graph-lifetime 和 frontier 两个 JSON 示例、适用范围及调用指南，入口收进左侧纯理论分析目录。19 项扩展测试及全量 424 项测试通过，复核 analyze、search 和单卡 B200 的 8192 输入 / 1024 输出逐步预测。

- **情景区间与成本前沿**。增加全情景可行交集、最差值 Pareto 筛选、敏感性、排序翻转与可选能耗。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.20.0（开发中）

- **多类负载预测与独立验证**。MPC 加入分租户工作量、阶段滞后及留出种子验证，核对同 QPS 下不同形状负载。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.19.1（开发中）

- **视觉输入、适配器与共享权重**。增加图像编码与文本联合计价、Multi-LoRA、共享张量去重和冷启动开销。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.19.0（开发中）

- **逐层组合与参数审计**。新增逐层配置与参数、状态和耗时审计，验证混合 GDN 与 MoE 组合及既有架构。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.18.1（开发中）

- **投机生成与有限输出回滚**。增加 Draft、MTP 线性头、树候选验证、KV 暂存与拒绝回收模型。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.18.0（开发中）

- **采样与用户可见延迟**。提供采样、候选合并、广播、CPU 与流式出口的端到端时钟。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.17.2（开发中）

- **专家容量与副本选择**。加入容量丢弃、改派与副本放置，核验接受数和丢弃数守恒。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.17.1（开发中）

- **物理链路与联合路由**。加入逐跳竞争、方向隔离、备选 NIC 选择与字节守恒测试。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.17.0（开发中）

- **PP 微批流水与回依赖**。接入不等微批、阶段队列、反馈依赖和连续层切分建议。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.16.3（开发中）

- **逐张量格式与跨精度传输**。按源、传输和目标三种布局计算独立字节、转换及附加显存。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.16.2（开发中）

- **缓存局部性与融合**。增加有限 L2、融合流量、溢出和多缓冲内核链模型。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.16.1（开发中）

- **分配生命周期与峰值显存**。显存时间线支持别名去重、双驻留、工作区复用与容量过滤。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.16.0（开发中）

- **统一依赖图与资源仲裁**。增加 Planner 静态图执行与共享资源计时，支持算子替换、关键路径及 CLI。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.15.12（开发中）

- **跨入口对照**。增加三入口确定性对照、配置快照和输出数量守恒检查。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.15.11（开发中）

- **逐步复核与搜索诊断**。修复可选复核路径中中点近似导致的漏选，人工 640 滑窗案例在 3.5 ms 约束下保留 batch 128。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.15.10（开发中）

- **统一 Token 指标**。静态与回放路径增加统一 token_slo 与间隔统计，保留原有调度约束。
- 已通过对应的 Planner 专项测试，公式与使用说明见 docs/extensions.md。

## 2026-12-27 · v1.15.9（开发中）

- **开放流量搜索**。修复 `min_task_goodput` 被传入预测函数引起的异常。单池和 PD 统一处理有效吞吐、达标率、单位成本及任务最大延迟、P95 与 P99 限制。
- **多种子筛选**。保留默认合并口径，新增 `slo_scope="per_seed"` 和 `--slo-scope per_seed`，按最差种子筛选及排序。保留每个种子的延迟分布与单位成本，并在 `search_metrics` 显示搜索口径。补充合并 P99 掩盖超限样本的反例和可运行示例。
- **验证**。新增三项搜索测试，完整 405 项通过。60 组随机回放覆盖 2,263 个任务，核对任务守恒、卡数上限、计费与时序。Python 与 CLI 示例、MkDocs 严格构建、Chrome 菜单及三个跨页面小节链接均通过。

## 2026-12-27 · v1.15.8（开发中）

- **MPC 跨窗修复**。无保留组时，预计延迟包含全部剩余启动时间。下线组按自己的排空时间计费，跨窗结转。当前窗扣除已观测的边界到达，避免与当前工作量重复。
- **诊断与验证**。补充三项回归及两个可手算的反例，12 项 MPC 测试通过。三卡 Qwen 示例复跑后，原有四组对照结果保持一致。

## 2026-12-27 · v1.15.7（开发中）

- **历史预测与不确定性**。新增 `MPCConfig`，逐种子按完整到达窗口更新分相位指数平滑，按预测步长结算 MAE、RMSE、偏差和上界覆盖率。允许指定先验与风险余量。
- **滚动调度**。通用 Planner 通过 `RolePool.mpc` 启用多窗口控制，动态规划联合选择在线组数和 P/D 或 H 布局，计入跨窗切换、复用权重、可用容量与期末积压。按预测 SLO 违约量、等效卡毫秒和变更次数排序，记录保持原布局的评分与收益。最优性限于有限预测模型，实际达标率仍按事件回放核验。
- **示例与文档**。新增三张 B200 的 Qwen3.8-27B 突发流量对照、Python 与 CLI 示例、13 个公式、切换次数与尾延迟图及三窗口手算。四个理论候选中三个通过回放，四窗风险系数 2 的单位达标成本最低。
- **验证**。新增 9 项测试，完整 399 项通过。小规模穷举核对最优评分、未来到达隔离、窗口边界及不可行降级通过。CLI 与 Python 成本排序一致，MkDocs 严格构建及 Chrome 左侧折叠菜单、公式、图片与五处关联入口检查通过。

## 2026-12-27 · v1.15.6（开发中）

- **固定 GPU 库存与动态部署**。Planner 的开放 PD 入口新增 `TrafficConfig.role_pool`，按物理组在 P、D、混合和离线间转换，支持多 DP、多 EP，按实际占用累计卡毫秒。混合组将本地 Decode 与分块 Prefill 放进同轮计价。
- **切换开销与缓存**。角色转换先停止接单，在 token 边界迁移可移动的 D 请求或排空，处理前缀交接、异步预热与图状态释放。按可复用比例装载剩余权重，同组 DP 全部就绪后上线。
- **流量预测与搜索**。对已知到达曲线积分估计前视需求，利用剩余工作量选择组数和 P/D 配比。Python `pool_policies` 和 CLI `--pool-policies` 支持在库存、预算、稳定性及尾延迟约束下比较完整策略轨迹的单位达标成本。
- **示例与文档**。新增 Qwen3.8-27B 三张 B200 突发流量示例、角色切换图、九个公式及五处关联入口。五个候选中四个可行，固定 HHH 在此短窗口中成本最低，任务 P99 为 53.183 ms。所有数值来自理论计算。
- **验证**。新增 8 项测试，完整 390 项通过。CLI 与 Python 对照结果一致，MkDocs 严格构建及 Chrome 左侧折叠菜单、公式、图片、章节链接检查通过。

## 2026-12-26 · v1.15.5（开发中）

- **开放流量与 PD**。通用 Planner 同时传入 `traffic` 和 `pd` 时，由同一事件时钟处理开放到达、准入、Prefill、KV 交付、Decode 和后续 Agent 依赖。任务级限流、超时和成本按外部任务统计，分别保留工作流与模型节点明细。
- **双池弹性与数据搬运**。新增 `PDScaling`，按两侧需求独立申请和退役实例。权重加载、前缀预热、缩容交接与活动 Decode KV 迁移参与带宽仲裁，迁移期间保留源和目标槽。每池至少一台，实例内部 DP=EP=1。
- **租户与联合搜索**。默认按租户隔离前缀键，可用 `prefix_group` 显式共享。按固定卡数和型号库存枚举 P/D 配比、流量和缓存候选，检查稳态、任务 P95/P99、达标率和单位成本。
- **文档与示例**。新增[联合调度公式与图解](docs/open-pd.md)、[三卡 Qwen 搜索](examples/serving/open_pd.py)、[十组结果](examples/serving/open-pd.csv)和[多租户 Agent 压力算例](examples/serving/open_agent.py)。给定短请求和候选集合下，联合约束通过的最高目标为 60 QPS，1P＋2D 的 P99 为 100.66 ms。结果为理论估算。
- **验证**。新增 18 项专项测试，全量 382 项通过。另回放 40 组随机配置，核对 CLI 的 60 与 80 QPS 边界。MkDocs 严格构建通过，浏览器检查左侧菜单、SVG、8 组公式及 5 个章节链接。

## 2026-12-26 · v1.15.4（开发中）

- **开放流量与长尾长度**。新增 `TrafficConfig`、`Tenant`、`Length` 和 `TrafficResult`。支持泊松、周期突发、固定间隔与截断 Pareto 输入输出。相同种子使用配对时钟和独立长度序列。
- **多租户与过载保护**。按 FIFO、优先级或 token 加权公平顺序补位，支持每实例保留槽、租户活动上限、令牌桶、队列上限、排队超时和过载分级拒绝。逐轮调用通用 Planner 混合批次计算，区分各类未完成原因。
- **弹性实例**。增加独立同构实例扩缩容、从零启动、权重加载共享带宽、空闲回收及卡时成本。区分预热、观测和排空阶段，按种子检查积压、队列变化、损失与租户达标率，支持最大可持续 QPS、有效吞吐和单位成本搜索。
- **文档与示例**。新增 [公式与曲线](docs/traffic.md)、[Qwen3.8-27B 实验](examples/serving/traffic_qps.py)、[配置](examples/serving/traffic.json) 和 [27 组对照](examples/serving/traffic-qps.csv)。在本例三个种子、20 QPS 步长下，固定单卡泊松、固定单卡突发、弹性一至两卡突发分别通过最高 140、80、160 QPS。结果为有限窗口理论估计。
- **验证**。新增 20 项专项测试，全量 364 项通过。核对 CLI 搜索、单请求计算和双实例冷启动分摊，MkDocs 严格构建通过，浏览器核验左侧菜单、10 组公式、SVG 及 5 个章节链接。

## 2026-12-26 · v1.15.3（开发中）

- **随机 Agent 模板**。新增 `AgentConfig`、`Step`、`Tool`。支持概率与工具结果分支、有限动态循环、独立失败、重试退避、单次及组超时、等待指定数量成功、抢先返回和取消。按实际发起次数累计工具费，记录每次尝试与整条任务达标状态。
- **在线缓存**。新增 `online` 淘汰及预取，用已准入路径的指数移动平均预测复用价值。预取只使用已知父前缀和声明的等待时间，沿用缓存及 PD 链路仲裁。
- **通用 Planner**。引入完整任务闭环补位、多种子 Monte Carlo 和按种子整组重采样的 95% 区间。可按任务 P95、P99 点估计或区间上界、达标率、吞吐和成本筛选，对并发、部署及缓存配置联合排序。详细轨迹保留首个种子，合并指标位于 `metrics.monte_carlo`。
- **文档与示例**。新增 [公式及复现命令](docs/agent-mc.md)、[B200 搜索脚本](examples/serving/agent_mc.py) 与[八组候选](examples/serving/agent-mc.csv)。Qwen3.8-27B 短输出合成任务每组 12 个种子、120 条任务，示例约束下按尾延迟点估计或区间上界筛选的最大并发分别为 7 和 4，仅用于理论比较。
- **验证**。新增 20 项专项测试，全量 344 项通过。核对 Python 与 CLI 的并发搜索及区间上界，MkDocs 严格构建通过，浏览器验证左侧折叠菜单、7 组公式和 5 个章节入口。

## 2026-12-26 · v1.15.2（开发中）

- **Agent 请求图与上下文**。新增多父 `parent_ids`，支持并行分支、等待全部返回后汇合、按边采样工具延迟及固定种子回放。首父提供历史，其余父节点按声明顺序贡献输出。按 `context_limit` 预留输出空间，保留固定前缀和最近上下文后重新匹配缓存。
- **未来复用收益**。`policy="future"` 按剩余潜在引用次数和块重算成本选择淘汰与准入。`prefetch_policy="future"` 在工具等待期间预估回读、换出和替换损失，预取与 PD 和计算共享物理资源。该模式使用已知轨迹，属于离线理论评估。
- **任务级 Planner**。按弱连通分量统计任务端到端分布、达标任务吞吐、最终答案吞吐和每达标任务成本。新增 `task_goodput`、`task_latency`、`task_cost` 目标以及延迟、吞吐和单位成本限制。保留单轮 SLO，闭环任务从实际到达时刻计时。
- **文档与示例**。新增 [公式与复现步骤](docs/agent-dag.md)、[Qwen3.8-27B 搜索脚本](examples/serving/agent_dag.py) 和[候选对照 CSV](examples/serving/agent-dag.csv)。本例 1P＋2D 的两种配置并列最高 2.741 任务/秒，2P＋1D 主动预取后吞吐下降。仅为三条合成任务的理论结果。
- **验证**。17 项新增专项测试、全量 324 项测试通过，另回放 100 组随机 DAG。核对 CLI 与 Python 六个候选，MkDocs 严格构建通过，浏览器验证左侧菜单、7 组公式与 5 个章节入口。

## 2026-12-26 · v1.15.1（开发中）

- **链路与内核仲裁**。新增可选 `CacheTopology`，将节点 PCIe、NVLink、RDMA、DRAM、NVMe 和逐卡 HBM 纳入 PD 事件时钟。缓存卸载、分段回读、主动复制、Decode 回传与 PD 传输共享带宽，记录引擎峰值、逐链路流量、重叠及后台排空时间。省略拓扑保留原行为。
- **调度与多轮复用**。Planner 支持最长匹配、预计最快和期限内最长复用三种选择，按 TTFT 余量派发预取并传递依赖优先级。加入热点块主动复制、父子轮次、工具等待、生成 ID 和逐请求预算，已完成的 Decode 整块可回传并参与后续匹配。
- **算例和文档**。新增 [链路公式与 Agent 复用](docs/cache-fabric.md)、[可复现脚本](examples/serving/agent_cache.py) 和[六组对照](examples/serving/agent-cache.csv)。两张 B200 做 P、一张 H200 做 D，四请求示例在 45 ms / 80 ms 约束下最高理论有效输出为 84.35 token/s，限于所列候选。
- **验证**。新增 14 项专项测试，全量 307 项通过，另用固定种子回放 80 组随机配置。核对命令行与 Python 结果，MkDocs 严格构建通过，浏览器验证左侧折叠菜单、7 组公式和 5 个章节入口。

## 2026-12-26 · v1.15.0（开发中）

- **Prefix Cache 与 Radix Tree**。新增 `PrefixCacheConfig`、`RadixTree` 和请求字段 `token_ids`、`cache_namespace`。按已完成的整块匹配最长连续前缀，保留首 Token 所需的计算，区分请求命中率和 token 命中率。支持按共享长度构造合成工作负载。
- **三级存储和异步预取**。按分片、精度及 GDN 边界快照计价，单卡预留 HBM，按 DP 副本和 EP 位置管理 DRAM、NVMe。模拟逐级卸载、回读、页锁定、回迁及 LRU、LFU、按重算成本淘汰。区分已有块淘汰和新块拒绝写入。
- **跨实例复用与调度**。支持单池和 PD 分离回放，按最长前缀及预计就绪时间选路，可读取其他实例的 HBM。命中后仍向 D 发送完整有效缓存。缓存复制使用专用理论队列，未与 P→D 网络和内核 HBM 联合仲裁。
- **联合搜索与示例**。接入 `predict`、`analyze`、`search` 和 CLI。按实算命中率、每卡 HBM 上限、SLO 和有效吞吐筛选策略。新增公式、前缀树图、配置和五组 CSV。在示例的 1 GiB HBM 上限及 60% 最低命中率下，1 GiB HBM + 1 GiB DRAM 达到 214.69 个有效输出 token/s。
- **验证**。新增 18 项测试，全量 293 项通过。Python 重跑 CSV 哈希一致，CLI 筛选结果吻合。MkDocs 严格构建通过，浏览器检查左侧折叠菜单、5 处交叉链接、6 个公式和示意图。未使用 GPU 实测数据。

## 2026-12-26 · v1.14.9（开发中）

- **动态合批和池内并行**。P 按 Chunk 边界接纳不同长度的请求，按每个 EP 位置分配 token 预算，跟踪未传完的源缓存。P、D 两池支持独立的 DP 副本和多 EP 组，复用 MoE 逐轮计价、显存和 CUDA Graph 模型。
- **逐层传输与 HBM 争用**。新增 `layerwise` 和 `dma_share`。按层、分块和源目标位置生成增量传输，GDN 只传最后状态。根据当前内核读写需求和 DMA 实际带宽共同推进事件时钟，记录逐卡带宽和分算子等待。默认保留原有分块计价。
- **路由与有效吞吐**。支持最少负载、轮转和预计最早完成三种选路。通用 Planner 与 CLI 联搜 P 端布局、D 端并行度及路由，按卡型库存、闲置许可和每小时成本筛选。新增 `objective="goodput"`，只计同时满足 TTFT 和全部输出间隔约束的请求所产生的 token。
- **文档与复现**。补充公式、动态合批和多 EP 例子、JSON 及 24 组 CSV。示例价格与带宽均为理论假设。Qwen3.8-27B 在 2 张 B200、3 张 H200 的库存及 11.5 单位每小时的预算下，给定候选中 2P + 1D、P batch=1 达到 261.33 合格 token/s。
- **验证**。新增 14 项测试，全部 275 项通过。v1.14.8 的 24 组基线结果复现一致。新算例 CLI 与 Python 排名首位的有效吞吐一致。MkDocs 严格构建通过，浏览器检查折叠菜单、8 个公式和 5 处交叉链接。未使用 GPU 实测数据。

## 2026-12-26 · v1.14.8（开发中）

- **异构 PD 部署**。新增 `PDConfig` 与 `PDResult`。P、D 各自选择设备、TP/PP/CP 布局、执行配置和池内拓扑，复用通用 Planner 的逐轮算子、显存和 CUDA Graph 计价。支持不同长度和到达时间、闭环客户补位、D 端动态合批及源缓存保留。
- **跨池异步传输**。按 Prefill 分块计算新增有效行，滑窗裁剪到最终驻留范围，GDN 状态仅传一次。按共享链路、实例收发端口和逐卡 HBM 分配带宽。事件时间线区分首 Token、传输尾部、D 等待与首个输出间隔，支持逐请求逐块核对流量。
- **配比和吞吐搜索**。接入 `predict`、`analyze`、`search`、`--pd` 和 `--pd-concurrencies`。在总卡数与分池库存内枚举实例配比、D 槽位、并发及分块参数，按每个请求的 TTFT 和每次输出间隔筛选可行方案。单实例内部 DP=EP=1，P 每次处理一个请求，传输和计算之间的 HBM 争用暂未扣除。
- **文档与复现**。补充异构 PD 计算公式、分块流水图、JSON 配置和 24 组 CSV。Qwen3.8-27B 四卡示例下，1P + 3D、8 并发在给定候选中达标且吞吐最高，输入 27,950.65 token/s、输出 436.73 token/s。均为纯理论推演。
- **验证**。新增 13 项测试，全量 261 项通过。逐块传输字节及首个输出间隔分解核对通过。CLI 与 Python 最优结果一致。MkDocs 严格构建通过，浏览器检查左侧折叠菜单、5 处交叉链接、8 个公式及 SVG 时间线。

## 2026-12-26 · v1.14.7（开发中）

- **异构 KV 重分片**。按源、目标位置余数交集、PP 层、TP 头与副本建立逐卡流量表。覆盖滑窗、分页、量化 scale、MLA 索引和 GDN 状态，分别计算最忙端点、节点、HBM 与启动时间。两池同设备同精度，外部源缓存已驻留，卡数预算只约束目标池。
- **分布式 DSA**。全局 Top-K 后计入 Bitonic 或 Radix 排序。先映射到本地行，再按 PCP 查询条带计算并集、掩码、物化工作区、事务对齐和随机访存波次。比较各卡完整路径，Decode 支持分片与 Split-KV，当前 token 不重复读。
- **通用 Planner**。增加 `reshard_kv`、`kv_source`、`kv_sources`、`reshard_startup_us` 与命令行参数，联合搜索目标并行度、融合策略及延迟约束。静态首块和连续批处理入场轮计入同步导入，保留同构池内的运行中迁移。暂不合并多个独立导入事件的跨池链路竞争。
- **文档与复现**。新增左侧折叠章节、逐卡手算和 24 → 16 卡 B200 算例。用 `python examples/distributed/reshard_sparse.py` 生成六组理论结果。8 行流式融合将示例 TTFT 从 58.7447 ms 降至 53.3206 ms，含 1.7902 ms 导入。
- **验证**。新增 12 项测试，全量 248 项通过。CLI 和 Python 最优结果一致。MkDocs 严格构建通过，浏览器验证侧栏折叠、五处交叉链接及 8 个公式，无 MathML 错误。未运行 GPU 实测。

## 2026-12-26 · v1.14.6（开发中）

- **分片 KV 迁移**。同构 DP 副本和 EP 位置按 TP、CP、PCP 对应通道传输。按最忙分片估算时延，按所有实际行数累计流量，分别核算量化 scale、滑窗尾页、GDN 状态、源页锁定、目标容量及并发 DMA。
- **嵌套 Split-KV**。在每卡有效 KV Tile 内分区，局部合并保留 FP32 分子、分母和最大值，全局只归一化一次。接入 CTA 饱和度、工作区复用、Graph 签名、动态回放和通用 Planner 搜索。
- **MLA 与 DSA**。支持 PCP 查询分片和 DCP 复用 TP 内压缩历史。计入历史补齐、PCP 输出恢复、吸收式查询、分层 Top-K 及 Softmax 状态交换。滑窗 GQA 暂限独立 CP，异构副本重分片尚未建模。
- **算例与验证**。补充[计算文档](docs/sharded-kv.md)、[复现脚本](examples/distributed/sharded_kv.py)和[四组搜索结果](examples/distributed/b200-sharded-kv.csv)。新增 12 项组合测试，全量 236 项通过。文档的迁移示例与 CLI 搜索结果已复核，MkDocs 严格构建通过，浏览器验证左侧折叠菜单与 6 处公式。

## 2026-12-25 · v1.14.5（开发中）

- 动态回放按真实候选批次选择 Prefill 算法和 Chunk 上限。计入 CUDA Graph 首次捕获、私有池、页预算和剩余时延，试算不改变已提交状态。
- 新增[五组复现实例](examples/distributed/context_scheduling.py)及动态调度测试。修复计数器作用域导致的固定调度回归，全量 224 项通过。另验证跨 DP、多 EP 及两者联合回放。文档内六条 CLI 命令全部跑通，MkDocs 严格构建通过，浏览器检查左侧菜单及 13 个公式无渲染错误。

## 2026-12-25 · v1.14.4（开发中）

- 联合枚举 TP、PP、DP、EP、CP、PCP、DCP 和节点内排布。让 TP 与 CP 组按真实步距拆分流量，修正多 EP 分发端点的 CP 跨度。
- 三项拓扑测试通过。双节点各四卡交换组顺序后，跨机路径从 Ring 转到 TP，原始和暴露时间一致。

## 2026-12-25 · v1.14.3（开发中）

- 新增 handoff 策略，GDN 传递卷积与矩阵状态，Gated GQA 按时间连续分片。保留默认复制路径供对照。
- 三项混合模型专项测试通过，核对权重、状态容量、链路字节、尾段及混批。

## 2026-12-25 · v1.14.2（开发中）

- MLA、DSA 和滑窗加入按位置切分 KV 的 CP 路径，保留完整查询，接入分布式候选合并、吸收式 Decode、页表和混合轮次。
- 全量 214 项通过。验证了窗口位置、局部 KV 重建行数、索引候选字节、选中位置和混合批次。

## 2026-12-25 · v1.14.1（开发中）

- 新增连续、轮转、Zigzag 与 Ulysses 的因果负载和通信模型。Planner 和 CLI 支持按算法、逐步重叠比例联合搜索。
- 20 项上下文测试通过，包含枚举核对尾块、跨节点、CUDA Graph 和通信收支。B200 四卡 Qwen3-8B、8192 输入、重叠比例 0.8 时 Zigzag 理论 TTFT 为 16.385 ms。

## 2026-12-25 · v1.14.0（开发中）

- **上下文并行**。通用 Plan 与 Planner 新增 CP、PCP、DCP，接入 predict、analyze、search、参数扫描、CLI 和动态回放。CP 与 PCP 占用独立卡，DCP 复用同一 KV 头的 TP 副本，三个维度默认均为 1。
- **Ring Attention**。按轮转分片推导因果位置对、最慢卡和逐分片 Tile 数。计入历史 KV 补齐、环形传输、双缓冲及跨节点最慢边。稠密模型分片处理投影和 FFN，混合 GDN 与 MoE 保留非注意力计算并还原完整输出。
- **分布式 Softmax 与 KV 容量**。Decode 按分片估算历史读取，计入查询和 FP32 局部统计量交换、单次归约及工作区。静态容量、共享前缀与动态调度统一按每组页覆盖的逻辑长度计算。暂不组合 MLA、DSA、滑动窗口、嵌套 Split-KV 或分片请求迁移。
- **文档和示例**。补充[公式与边界](docs/context-parallel.md)、并行维度、统一公式、拓扑、显存、搜索说明和[九组 B200 算例](examples/distributed/context_parallel.py)。分别复算 Qwen3-8B 与 Qwen3.8-27B 的 1023 次 Decode。
- **验证**。全量 204 项测试通过，含新增 15 项。CLI 两组固定计划与 CSV 的 TTFT、TPOT 一致，8 卡搜索返回 10 个符合卡数的结果。MkDocs 严格构建通过，浏览器验证左侧折叠菜单和 13 处公式。

## 2026-12-25 · v1.13.6（开发中）

- **CTA 驻留与波次**。新增[驻留计算](src/ifsim/residency.py)，按线程、寄存器和共享内存对齐约束筛选 Tile，输出 GEMM、Grouped GEMM 与分块 Attention 的驻留瓶颈、波数和尾波。
- **SM 抢占**。支持按阶段、层和内核模拟等待当前块结束或暂停保存，分开报告借用方可用时刻、状态读写量和原内核延迟。接入通用 Planner、连续批处理与 CLI 搜索，默认关闭。
- **CUDA Graph 显存池**。按副本和执行形状跟踪独立或共享池高水位，计入静态显存、动态准入和迁移容量检查。试算不提交池增长，图内临时区不重复计费。
- **文档与验证**。新增[公式推导](docs/sm-residency.md)和[单卡 B200 算例](examples/models/qwen3.8-27b/sm_residency.py)。189 项单元测试通过，九组 CLI 搜索的 TTFT 与示例 CSV 一致。MkDocs 严格构建通过，浏览器验证左侧菜单可展开并访问新页，10 处公式正常渲染。

## 2026-12-25 · v1.13.5（开发中）

- **CUDA Graph**。新增 [CudaConfig 和提交模型](src/ifsim/cuda.py)，静态批次和请求回放支持关闭、仅纯 Decode、全部轮次三种策略。按副本和执行形状记录首次捕获与复用，试算不改变图缓存。普通提交、捕获和回放的暴露时间均为可配置的理论假设，默认零开销。
- **Stream 与 DMA**。区分复制流 FIFO 和两端 DMA 引擎等待，整笔原子分配源、目的端资源。每笔记录接纳、引擎启动与写回时刻，等待和争用分别核算。
- **逐内核资源仲裁**。按模型层序展开计算与通信依赖，逐段核算内核和复制的 HBM、端口竞争，支持公平、计算优先、复制优先三种假设。沿用原版轮平均模式作为对照，多 EP 沿用 Planner 的关键源端。
- **Planner 与文档**。predict、analyze、search、sensitivity 和 CLI 接入 CUDA 参数。新增[公式与示例](docs/cuda-streams.md)、[复算脚本](examples/models/qwen3.8-27b/cuda_streams.py)、[3 组 Graph 对照](examples/models/qwen3.8-27b/b200-cuda-graph.csv)和 [12 组流及引擎对照](examples/models/qwen3.8-27b/b200-cuda-streams.csv)。README 开头及左侧折叠菜单保持原有组织。
- **验证**。新增 [12 项测试](tests/test_cuda.py)，全量 175 项通过。65 组混合轨迹的 73 次迁移通过传输量和时间检查，CLI Graph 搜索与示例结果一致。MkDocs 严格构建通过，5 个公式渲染为 MathML。

## 2026-12-25 · v1.13.4（开发中）

- **多请求并发迁移**。跨 DP 回放支持在途上限，逐笔预留目的端槽位、KV 页和 GDN 状态，写回完成后独立切换请求归属。默认保留单笔在途及计算独立的估算。
- **带宽与计算争用**。新增[资源分配与时间推进](src/ifsim/fabric.py)。按启动、源读、传输、目的写拆分工作，区分卡端口、节点带宽和 HBM。动态分配资源，记录各段速率、复制等待和计算停顿，按实际完成时间更新输出时刻和 SLO。
- **通用 Planner**。predict、analyze、sensitivity、search 及 CLI 支持 max_inflight 和 contention，支持联合搜索并发上限和争用情景。新增[并发迁移公式](docs/concurrent-migration.md)、[四卡 B200 脚本](examples/models/qwen3.8-27b/concurrent_migration.py)及 [16 组理论结果](examples/models/qwen3.8-27b/b200-concurrent-migration.csv)。机内两笔迁移共享端口与计算资源时，复制实际占用 0.270700 ms，计算额外等待 0.129270 ms。
- **验证**。新增 [12 项测试](tests/test_fabric.py)，全量 163 项通过。150 组混合轨迹的 167 次迁移通过守恒检查，旧版 14 组算例耗时在浮点误差内一致。CLI 联合搜索的 6 组同配置结果与 CSV 一致。MkDocs 严格构建通过，6 个公式渲染为 MathML。

## 2026-12-25 · v1.13.3（开发中）

- **文档导航**。README 和文档首页以项目简介、快速开始为主，更新记录集中在本日志。左侧一级分组默认折叠，进入文章时展开所在路径。调度页面归入「请求调度」，算子手册按功能分成五组。MkDocs 严格构建通过，Chrome 已验证桌面端五个分组的展开与收起、算子页定位和手机端菜单跳转。

- **跨 DP 调度**。新增[多副本事件回放](src/ifsim/dp_schedule.py)，支持轮询、按预测剩余行分配、独立副本时钟和全局闭环补位，复用原有 EP、混合批次与双时限调度。默认仍按独立 DP 轮询执行。
- **跨副本迁移**。在两个副本的轮次边界试算候选，支持负载均衡和成本感知选择，核算 TP、PP、EP、DP 对应分片的物理位置、链路、HBM、有效 KV 和 GDN 递归与卷积状态。复制完成后转移所有权。
- **异步复制**。两端为传输保留显存，允许独立请求继续计算。按两端计算区间并集统计重叠和暴露时间，保留迁移流的完整等待。当前限制同构副本和单笔在途跨 DP 复制。
- **Planner 与文档**。predict、analyze、sensitivity、search 和 CLI 接入调度参数。新增 [DP 公式与逐轮复算](docs/dp-migration.md)、[两卡 B200 示例](examples/models/qwen3.8-27b/dp_migration.py)和 [14 组理论结果](examples/models/qwen3.8-27b/b200-dp-migration.csv)。Qwen3.8-27B 示例传输 179.75 MiB，机内允许完全重叠时总耗时由固定归属的 126.17327 ms 降至 125.83024 ms。
- **验证**。新增 [14 项测试](tests/test_dp_schedule.py)，全量 151 项通过。另用 40 组混合轨迹检查输出数、时序和迁移互斥。CLI 联合搜索与 CSV 一致，MkDocs 严格构建通过，6 个公式渲染为 MathML。已在本地安装 1.13.3，git diff --check 通过。

## 2026-12-25 · v1.13.2（开发中）

- **预测调度**。新增 [ServingConfig](src/ifsim/serving.py)，支持固定先验续估和按副本已完成样本计算条件分位数。预测结果用于 EP 分配、滚动预留和迁移选择，逐轮报告预测及首次预测误差。默认保留已知长度对照和固定源端。
- **运行中 KV 迁移**。同一 DP 副本内每轮最多切换一个 EP 源端，比较负载均衡与成本感知策略。核算有效行、整页容量、量化 scale、TP 分片、PP 阶段、节点内外带宽和两端 HBM。试算联合执行路径，检查容量、进度及截止时间，将复制计入实际回放时钟。
- **通用 Planner**。predict、analyze、sensitivity、search 与 CLI 支持预测和迁移配置，可联合搜索迁移策略和 EP 布局。
- **文档与示例**。新增[公式与第 7 轮复算](docs/kv-migration.md)、[两批请求对照脚本](examples/models/deepseek-v32/kv_migration.py)和 [9 组理论结果](examples/models/deepseek-v32/kv-migration.csv)。8 张 B200 的 12 请求示例中，在线预测配合成本感知策略迁移 J，整条轨迹从 177.50857 ms 降至 177.42149 ms。另一个例子显示按负载迁移会增加首批完成时间。
- **验证**。新增 [10 项测试](tests/test_serving.py)，覆盖未来输出隔离、分位数、DP 历史、预留增长、容量拒绝、跨机传输和时限。全量 137 项通过，CLI predict 和 search 已复算。MkDocs 严格构建通过，7 个公式渲染为 MathML。本地安装版本为 1.13.2，git diff --check 通过。

## 2026-12-25 · v1.13.1（开发中）

- **多 EP 持续批处理**。新增[跨卡调度](src/ifsim/ep_schedule.py)，在独立 DP 副本中按 EP 源端维护并发、token 预算、KV 页和抢占状态，按整组共同完成时间核算 TTFT 与逐次输出间隔。多 EP 使用分组 MoE，EP=1 保留单源调度路径。
- **动态专家负载**。支持每轮不等长 token 向量和零输入源端。按前缀总行数生成路由，支持热度序列与热点编号轮转。空闲源端仍可接收专家任务，逐卡统计专家工作区、转换缓冲与峰值显存。
- **请求放置与搜索**。支持 round_robin 和 least_loaded。仅重新分配尚未开始的请求，已运行请求的 KV 保持原卡。predict、analyze、sensitivity、search、CLI 和双时限调度接入新路径。支持限制 EP 规模，联合搜索 EP 策略、专家放置与微批数。混合 EP 规模对照统一使用分组计价。
- **文档与示例**。新增[逐轮公式与调度说明](docs/ep-continuous.md)、[12 请求轨迹](examples/models/deepseek-v32/ep-arrivals.json)、[复算脚本](examples/models/deepseek-v32/ep_continuous.py)、[8 组汇总](examples/models/deepseek-v32/b200-ep-summary.csv)与 [160 轮明细](examples/models/deepseek-v32/b200-ep-rounds.csv)。固定 B200 TP=2、EP=4、移动热点与交错放置时，轮询和按剩余工作量分配的理论吞吐分别为 175.16 和 278.58 tok/s。该策略使用轨迹中已知的输出长度。
- **验证**。新增 10 项测试，覆盖不等长路由守恒、零输入卡接收、静态一致性、KV 归属、分页抢占、跨源时限、闭环 DP、跨机拓扑、搜索和异常参数。全量 127 项通过，CLI 复算与 CSV 一致。MkDocs 严格构建、5 个公式渲染和 git diff --check 通过。

## 2026-12-25 · v1.13.0（开发中）

- **专家负载与放置**。新增 [MoEConfig 与整数路由模型](src/ifsim/moe.py)，支持热点比例、连续和交错放置。逐微批输出专家行数、源卡到目的卡的路由矩阵、各卡计算时间和最慢卡。未传 moe 时保留原有覆盖模型。
- **Grouped GEMM 与权重**。在[硬件执行模型](src/ifsim/execution.py)中按每个活跃专家的实际行数计算 Tile、Wave 与权重重读。区分全量常驻容量、最慢卡与全组逻辑读取、HBM 和 L2 操作数流量。支持量化、单独专家投影覆盖及共享专家独立计价。
- **EP 通信流水线**。按机内、跨机端点峰值估算 Dispatch 和 Combine，计入路由元数据、排列、逆排列、打包、解包、加权合并与可选启动耗时。按先后依赖计算隐藏和可见通信，预留分发回收缓冲和最忙卡专家工作区。
- **通用 Planner**。predict、analyze、sensitivity、search 与 CLI 可选择分组模型、搜索放置策略和微批数。支持静态、混合批次及 EP=1 持续调度。多 EP 异步到达仍未建模。
- **文档与案例**。新增[公式和复算指南](docs/moe-pipeline.md)、[对照脚本](examples/models/deepseek-v32/moe_pipeline.py)与 [12 组结果](examples/models/deepseek-v32/b200-moe.csv)。固定 8 张 B200、EP=8、全局 8 请求、每请求 8192/1024。25% 热点、交错放置、4 微批且允许完全重叠时，理论 TTFT 560.48 ms、TPOT 5.771 ms。合成路由和重叠比例均为情景假设。
- **验证**。新增 10 项测试，覆盖路由守恒和切分不变性、机内跨机端点、非等长分块、权重重读与量化、通信重叠、显存、持续回放、搜索和异常参数。全量 117 项通过，CSV 重跑一致。CLI 固定配置与联合搜索、MkDocs 严格构建、7 个公式渲染及 git diff --check 通过。

## 2026-12-25 · v1.12.0（开发中）

- **DSA 位置排序**。在 Top-K 之后独立计价 index_sort。支持 Bitonic 共享内存排序和四轮 Radix 排序，跳过无需截断及单位置行，分别统计标量操作、分层流量和临时空间。默认 presorted 保留旧结果。
- **随机访存**。在[稀疏位置计算](src/ifsim/sparse.py)中按连续区间、分区和页边界核算额外事务字节。加入可配置的 Gather 延迟与并行段数，和带宽、计算时间取最大值。默认不增加对齐与延迟成本。
- **跨查询融合**。在[潜在注意力模型](src/ifsim/latent.py)中新增 streaming 和 materialized。计入归并暂存、掩码检查与同步等待。跨头复用模式独立生成 dsa_union，主核不再重复归并。串行排序、并集和 Split-KV 缓冲按峰值复用。
- **通用 Planner 与文档**。predict、analyze、sensitivity、持续调度与 CLI 接入新参数。search 支持联合搜索融合方式、行数、Chunk Size 与 KV 分区。新增[公式与使用说明](docs/dsa-costs.md)、[对照脚本](examples/models/deepseek-v32/dsa_costs.py)和 [10 组 B200 理论结果](examples/models/deepseek-v32/b200-dsa-costs.csv)。示例中的传输粒度、并行度和延迟均为情景假设。
- **验证**。新增 9 项测试，覆盖排序触发与补齐、逐页事务枚举、延迟瓶颈、共享列表、同步、工作区峰值、量化回放、搜索与参数检查。全量 107 项通过，CLI 逐步计算与 CSV 一致。MkDocs 严格构建、7 个公式渲染和 git diff --check 通过。

## 2026-12-25 · v1.11.0（开发中）

- **滑动窗口 MLA**。支持从模型配置继承窗口或通过 sliding_window 覆盖。统一历史重建、因果分块、索引器扫描、Decode 分区、分组比例因子和缓存容量。静态批次与持续调度均按窗口限制常驻页数。
- **DSA 位置分布**。新增[稀疏位置计算](src/ifsim/sparse.py)，提供 recent、sink_recent、striped 和窗口内 compact 四种确定性布局。按实际绝对位置核算分区查页，保留默认 scattered 保守假设。位置分布均为理论情景。
- **跨查询融合**。同请求同块内按位置并集加载 KV，分别核算有效配对、填充、非空 Softmax 更新、列表合并、掩码和 CTA 共享内存。新增加载行数、节省行数和融合操作计数。默认逐行，Decode 保持独立。
- **Planner 与文档**。predict、analyze、sensitivity、search 和 CLI 接入新参数，可联合搜索融合行数、分区数和 Chunk Size。新增[推导与复算指南](docs/window-fusion.md)、[示例](examples/models/deepseek-v32/window_fusion.py)和 [16 组 B200 结果](examples/models/deepseek-v32/b200-window-fusion.csv)。固定 TP=8、8192/1024、窗口 4096、recent 时，16 行融合的理论 TTFT 为 136.29 ms，TPOT 为 1.6597 ms。
- **验证**。新增 8 项测试，覆盖窗口边界、稀疏位置枚举、分区跨页、融合掩码与尾块、缓存重建、量化回放、搜索与非法参数。全量 98 项通过。CLI 联合搜索、MkDocs 严格构建、6 个公式渲染和 git diff --check 通过。

## 2026-12-25 · v1.10.0（开发中）

- **MLA 分块模型**。新增 [latent_cost](src/ifsim/latent.py)，分别计算 Prefill 全量重建和 Decode 吸收投影路径的有效配对、填充、在线 Softmax、压缩缓存读取与多级访存。分区归约使用潜在维度，当前 token 计入可见范围。原 ideal 模式保持兼容。
- **DSA 索引与稀疏读取**。将因果全量打分、ReLU、加权归约、Top-K 比较、位置读取和稀疏主核分开计价。增加 compact 与 scattered 两种位置分布假设，纳入索引键分组比例因子、页表访问和索引临时显存。
- **通用 Planner**。flash、paged、split_kv 支持 MLA 和 DSA，覆盖 predict、analyze、search、分块、混合批次与持续调度。CLI 增加 --dsa-layout，sensitivity 支持 index_top 和 dsa_layout。暂不支持滑动窗口 MLA。
- **文档与案例**。新增[详细推导](docs/latent.md)、[对照脚本](examples/models/deepseek-v32/latent_backends.py)和 [12 组结果](examples/models/deepseek-v32/b200-latent.csv)。固定 B200 TP=8、FP8 线性层、BF16 KV 和单请求 8192/1024，逐步核算 1023 次 Decode。16 分区时密集 MLA 对照与 DSA 的理论 TPOT 分别为 1.6306 和 1.6694 ms。
- **验证**。新增 9 项测试，覆盖因果配对、稀疏上限、布局、分组缓存、分区显存、混合批次通信、动态回放、搜索与参数检查。全量 90 项通过。CLI predict、analyze 与 CSV 相符，MkDocs 严格构建及 git diff --check 通过。

## 2026-12-25 · v1.9.0（开发中）

- **Attention 理论模型**。新增 [attention.py](src/ifsim/attention.py)，按因果掩码和滑动窗口计算 FlashAttention 有效位置、填充块、在线 Softmax、分层流量和共享内存容量。PagedAttention 增加逻辑页表与跨页查询，Split-KV 增加 Decode 分区、FP32 临时结果及独立归约。
- **通用 Planner**。predict、analyze、search、sensitivity 和 CLI 支持选择后端、分块、表项宽度与并行度假设。可联合搜索分区上限和 Chunk Size。静态、混合和持续批次共用计价路径，显存检查纳入页表和峰值工作区。默认保留 ideal，GDN 不变，专用分块暂不覆盖 MLA、DSA。
- **文档与示例**。新增[公式和复算指南](docs/attention-backends.md)与 [B200 对比脚本](examples/models/qwen3.8-27b/attention_backends.py)。单请求 8192 输入、1024 输出逐步计算，按 148 个 CTA 饱和时 8 分区 TPOT 为 7.196572 ms。按 1 个 CTA 饱和时，单层首步以 1 分区最快。均为理论情景。
- **验证**。新增 8 项测试，覆盖分块枚举、页边界、量化比例因子、跨层工作区复用、归约、混合批次、搜索和旧路径。全量 81 项通过。CLI 逐步分析与 CSV 一致，MkDocs 严格构建及 git diff --check 通过。

## 2026-12-25 · v1.8.0（开发中）

- **硬件感知 Roofline**。新增[执行模型](src/ifsim/execution.py)与 ideal、hardware_aware、scenario 三种模式。原理想模式继续作为默认。线性层按 Tile 对齐、寄存器、线程及共享内存筛选候选，计算理论驻留、填充、CTA 和 Wave。占用率仅作诊断。
- **多级访存与条件估算**。区分 HBM、L2 和共享内存流量，支持显式效率、重复读取复用率及可选特殊函数吞吐。内置 H100 SXM 和 B200 SXM 示例假设，可由 JSON 替换。无需 GPU、模型权重或实测数据。
- **通用 Planner**。接入 predict、analyze、search、sensitivity、量化路径、混合批次和双约束调度。可输出每次内核的资源时间、瓶颈、选中 Tile、调用次数与 Decode 采样权重。Attention 和递归本体保留原有逻辑工作量，未模拟专用分块内核。
- **文档与复算**。新增[公式与假设说明](docs/execution.md)、[复算脚本](examples/models/qwen3.8-27b/roofline.py)、[配置 JSON](examples/models/qwen3.8-27b/b200-execution.json)、[模式对照](examples/models/qwen3.8-27b/b200-roofline.csv)和 [Tile 明细](examples/models/qwen3.8-27b/b200-tiles.csv)。BF16、8192 输入、1024 输出的单请求示例 TTFT 分别为 204.805、261.463、264.566 ms。
- **验证**。73 项单元测试通过，含[执行模型测试](tests/test_execution.py)。复核逐算子计时、混合轮总和与加权 Decode 时间，验证三个 CLI 入口、JSON 配置、MkDocs 严格构建及 git diff --check。仅本地验证，未发布。

## 2026-12-25 · v1.7.2（开发中）

- **容量一致性**。静态 KV 占用改用实际处理的 P + O − 1 个位置再分页。8192 输入、1 输出、每页 16 行的单请求按 512 页计，消除 Qwen3.8-27B 两条路径间 1 MiB 的差异。更新[显存公式](docs/memory.md)及相关回归断言。
- **连续请求敏感性**。sensitivity 读取实际请求数、时间线轮数、峰值字节和目标达标率，支持修改轨迹输入输出长度与截止时间，不修改原始轨迹。新增[分页与扫描测试](tests/test_consistency.py)，64 项单元测试通过。

## 2026-12-25 · v1.7.1（开发中）

- **默认预算**。Python、CLI、调度器和批量搜索统一使用 `max_num_batched_tokens=16384`，每副本每轮由 Prefill 和 Decode 共用。保持显式覆盖和 Python 的 None 取消上限语义。更新[分块文档](docs/chunked.md)与[连续调度文档](docs/continuous.md)。
- **并发复算**。为避免分块后请求异步完成导致补位时间错误，增加可选 `closed_loop=True` 和 `--closed-loop`。更新[并发脚本](examples/models/qwen3.8-27b/concurrency_8192.py)、[结果表](examples/models/qwen3.8-27b/b200-concurrency-8192.csv)及[部署案例](docs/search.md)。重放 1 至 10 并发共 550 个请求，9 并发理论输出 976.34 tok/s，10 并发有 1 条首 Token 超限。
- **验证**。62 项测试通过。CLI 默认与显式覆盖、MkDocs 严格构建及 git diff --check 均通过。仅本地验证，未发布。

## 2026-12-25 · v1.7.0（开发中）

- **单卡并发容量算例**。补充[闭环与突发到达对照](docs/search.md)、[按并发生成请求的脚本](examples/models/qwen3.8-27b/concurrency_8192.py)和 [CSV](examples/models/qwen3.8-27b/b200-concurrency-8192.csv)。BF16、8192 输入、1024 输出、首 Token 2 秒与间隔 30 ms 约束下，单卡 B200 闭环理论上限 9 并发。逐档扫描 1 至 10，完整重放 90 请求，92070 个间隔均达标。突发到达的 1 并发对照组有 9 条请求首 Token 超限。

- **双约束动态分块**。在[调度器](src/ifsim/continuous.py)增加首 Token 截止时间排序、后续输入分块独立估时与队尾分块调整。优先保障驻留 Decode，按轮保护最早到期的入选输入。仅设置 TPOT 或不设置目标时保留旧策略。
- **通用 Planner**。Python 新增 `target_ttft_ms`，CLI 新增 `--target-ttft-ms`。predict、analyze 报告首 Token 余量、受限时段及双达标率。search 逐请求和逐间隔过滤，保留原有平均值约束。
- **公式与算例**。新增[双约束推导及命令](docs/dual-slo.md)、[三请求轨迹](examples/models/qwen3.8-27b/deadlines.json)、[复算脚本](examples/models/qwen3.8-27b/dual_slo.py)及 [CSV](examples/models/qwen3.8-27b/b200-dual.csv)。B200 理论案例中，19.5 ms / 8 ms 双目标让 C 分为 189 + 67 行，B 的 TTFT 从 19.78774 ms 降到 19.49855 ms，3 个请求全部达标。
- **验证**。59 项单元测试通过，含 [8 项双约束测试](tests/test_dual.py)。另核对 60 组随机轨迹的时间、Token 与缓存预算、两类超限数。三个 CLI 入口已验证，12 组搜索候选中 5 组满足双约束。MkDocs 严格构建及 git diff --check 通过。仅本地验证，未发布。

## 2026-12-25 · v1.6.0（开发中）

- **动态分块**。在[连续批次调度器](src/ifsim/continuous.py)加入每轮时间预算、整图候选试算、整数二分和保留状态的 Prefill 暂停。启用目标后优先保护驻留 Decode，未指定目标时保留原策略。
- **TPOT 约束**。Python 与 CLI 通过 `target_tpot_ms` 和 `--target-tpot-ms` 启用。predict、analyze 提供逐轮选块、超限间隔和达标率。search 排除任一间隔超限的方案，仍支持 `max_tpot_ms` 请求平均值过滤。容量与时间达标分开报告。
- **推导与扫参**。新增[公式及复现步骤](docs/dynamic.md)、[B200 示例](examples/models/qwen3.8-27b/dynamic_chunks.py)与 [CSV](examples/models/qwen3.8-27b/b200-dynamic.csv)。8 ms 目标下 D 分为 294 + 219 行，全程 17 个间隔达标，C 的 TTFT 增至 33.35 ms。第 10 轮的临界值经原静态混合批次独立复算。
- **验证**。51 项单元测试通过，含 [8 项新增测试](tests/test_dynamic.py)。另对 60 组随机请求轨迹核对时间、Token 守恒、页预算与超限次数。三个 CLI 入口、六种搜索候选、MkDocs 严格构建与 git diff --check 通过。仅本地验证，未发布。

## 2026-12-25 · v1.5.0（开发中）

- **第 7 轮逐算子拆解**。新增[计算推导](docs/round7.md)、[复算脚本](examples/models/qwen3.8-27b/round7.py)和 [26 条明细](examples/models/qwen3.8-27b/round7.csv)。解释共享投影、独立注意力与 GDN 状态、两行 LM Head。固定本轮输入时，串行 14.50231 ms，合批 7.84726 ms。逐项核对 Planner 耗时，43 项测试与 MkDocs 严格构建通过。

- **连续批处理图解**。新增[四请求时间线与第 7 轮推导](docs/continuous-b200.png)和[绘图脚本](examples/models/qwen3.8-27b/draw_continuous.py)。用 Planner 输出校验 Gate + Up 投影耗时及整轮算子求和，核对 MkDocs 构建后的图片引用。

- **Continuous Batching**。新增[按请求重放的调度器](src/ifsim/continuous.py)。支持异长输入输出、动态到达、稳定排队、轮末释放、持续补位和 DP 轮询分配。可选择先到先服务或优先级调度。
- **抢占与显存**。按请求核算 KV 页、GDN 状态和分块工作区。支持优先级或容量触发的释放与重算，也可预留最终页数并禁止抢占。单请求无法推进时报告不可行。
- **通用 Planner**。predict、analyze 和 search 接受同一份请求轨迹。合并逐行投影、FFN 和通信，按历史长度分别计算注意力与递归。报告逐轮算子耗时、排队时间、重算量、TTFT、TPOT、输出间隔分位数与吞吐。动态模式暂限 EP=1。
- **文档与示例**。新增[公式与自动生成的时间线](docs/continuous.md)和 [B200 四请求轨迹](examples/models/qwen3.8-27b/arrivals.json)。理论算例中 C 的 TTFT 从 33.35 ms 降至 13.09 ms，B 重算 258 行，吞吐从 187.25 降至 185.45 tok/s。
- **验证**。43 项单元测试通过，含 8 项新增测试。另用固定种子随机生成 50 条轨迹检查 Token 守恒、等待与服务时间。三个 CLI 入口、6 个候选方案、MkDocs 严格构建与 git diff --check 均通过。仅本地验证，未发布。

## 2026-12-25 · v1.4.0（开发中）

- **分块 Prefill**。新增 [schedule.py](src/ifsim/schedule.py)。模型级块长、GDN 内部块长、KV 分页和已命中前缀独立设置。逐轮统计尾块、历史 KV、卷积与递归状态、选行和矩阵权重重读。
- **混合批次**。同轮的前台输入与已有 Decode 请求合批执行共享投影。支持固定历史长度、剩余步数、提前退出及释放预算。已有请求在 Prefill 期间的服务间隔、前台 TPOT 与合计吞吐分开报告。两组内各自等长，未模拟随机到达队列。
- **通用 Planner**。接入 GQA、GDN、MLA/DSA、MoE、混合精度与跨机拓扑。增加逐轮报告、分块候选搜索和最长混跑间隔约束，最大批量按 Token 预算分段搜索。
- **文档和算例**。新增[理论推导与示例](docs/chunked.md)、[B200 分块扫描](examples/models/qwen3.8-27b/b200_chunks.py)和两份 CSV。单请求 8192 输入分为四轮时，BF16 工作区从 993.5 MiB 降到 248.375 MiB。结果为纯理论估算。

- **验证**。35 项测试通过，包含 [10 项调度测试](tests/test_schedule.py)。严格构建文档并执行手册的 3 条命令和 Python 示例。B200 扫描覆盖 14 组方案、254 轮。单请求与 8 条已有请求混跑，最长间隔限制 20 ms 时，给定候选中 512 Token 的前台 TTFT 最短。

## 2026-12-25 · v1.3.0（开发中）

- **量化与反量化**。新增 [precision.py](src/ifsim/precision.py)。按本地矩阵计算打包、缩放、可选整数零点、尾块和转换工作量。支持带宽下界、片上融合和独立转换。
- **Planner**。接入 NVFP4、FP8、INT8、INT4 和混合精度覆盖。predict、analyze、search、sensitivity 与 CLI 共用算子图。按阶段核算常驻参数、量化数据及最大临时缓冲。保留旧 dtype 简化口径。
- **KV 与报告**。支持 8 位缓存的分组缩放和读写转换，报告增加辅助操作吞吐与耗时、活跃权重和缩放流量。转换吞吐默认用标量峰值近似，允许用户设置。
- **文档与示例**。新增[量化手册](docs/precision.md)。B200 五种精度对比直接使用通用 Planner，重新生成 [1023 步结果](examples/models/qwen3.8-27b/b200-8192-1024-precision.csv)。融合 INT4 和 NVFP4 平均 TPOT 分别为 1.834961 和 1.990939 ms，与旧带宽下界吻合。
- **验证范围**。新增[精度回归测试](tests/test_precision.py)，覆盖分组尾部、共享权重、混合分片、MoE、缓存精度和两种执行路径。共 25 项测试通过，MkDocs 严格构建通过，并在项目虚拟环境运行了手册中的 6 条 CLI 示例和 Python 示例。数值为理论估算，未做 GPU 实测或模型质量评估。

## 2026-12-25 · v1.2.0（开发中）

- **权重精度对比**。新增 [B200 五种权重精度 TPOT 复算](examples/models/qwen3.8-27b/b200_precision.py)，逐步核对 BF16 带宽瓶颈并按投影计入缩放字节。CSV 另列保留 BF16 输出头的情形。

- **B200 单请求 TPOT**。补充 [8192 输入、1024 输出的复算脚本](examples/models/qwen3.8-27b/b200_decode.py) 和逐步、逐算子 CSV。1023 个间隔的平均值与 exact_decode 结果一致，平均 6.774258 ms/Token。

- **推理流程图**。在混合模型页面加入 [B200 逐算子流程图](docs/b200-flow.svg)，按 CSV 标注 22 种算子单次与累计耗时，分别列出两处残差归一化。运行 `python examples/models/qwen3.8-27b/draw_flow.py` 可重新生成 SVG。

- **硬件库**。对照 AISim 949b38b8 的 15 份系统配置，加入设备短名、节点和机架互联预设。新增 `--system-topology node|rack`。未引入经验校准，缺失标量峰值的假设见[配置说明](docs/config.md)。
- **B200 单卡分析**。新增[复算脚本](examples/models/qwen3.8-27b/b200_report.py)和[逐算子 CSV](examples/models/qwen3.8-27b/b200-8192-1.csv)。8192 输入、1 输出、BF16 单请求的 22 个非零算子合计 204.8054 ms，已按算子与 Planner 核对。

- **算子库**。增加 RMSNorm、L2Norm、Fused Add RMSNorm、Gated RMSNorm、Activation、SiLUAndMul、SigmoidAndMul、Softmax、RoPE、Fused QK Norm RoPE、Causal Conv1D、GDN Gate、Recurrent Delta Rule 和 Chunk Delta Rule。Work 增加特殊函数次数和常驻状态字节数。
- **计算口径**。扩展逐元素、归约、查表、带前缀的注意力和 TopK。支持比较 SwiGLU 激活融合前后的流量。旧模型默认沿用 1.1 口径。
- **组合模块**。新增 GDN、Gated GQA、词表并行 Embedding 和 LM Head。支持指定 Prefill 投影行数和可选 Logits AllGather。
- **模型与并行**。加入 [Qwen3.8-27B 文本配置](examples/models/qwen3.8-27b/config.json)。按实际层序规划 PP，按 TP 切分头和词表。分别核算固定状态、分页 KV 和分块工作区，接入已有跨机拓扑、报告和搜索。
- **命令行**。新增 `--chunk`、`--logits-to-keep`、`--gather-logits`、`--detailed` 和 `--unfused-swiglu`。
- **文档**。新增 14 个算子页面和[混合模型示例](docs/hybrid.md)。算子页在构建时执行 Python 公式生成 H100 估算表。
- **验证**。新增[回归测试](tests/test_hybrid.py)。BF16 单请求文本主干共 26,895,998,464 个参数，固定状态 147.75 MiB，KV 增量每位置 64 KiB。核对 Qwen3-8B 与 DeepSeek-V3.2 的既有默认示例。
- **构建检查**。13 项测试全部通过，覆盖系统预设、B200 算子报告、非均匀 PP、跨机 TP、共享前缀、精度切换和非法分片。MkDocs 严格构建通过，检查了 26 个算子页的 H100 结果并运行了混合模型页面的 Python 示例。
- **范围**。未计视觉编码、MTP 和采样。特殊函数与比较次数单列，分块计算按理想融合边界估算，尚无 GPU 实测。

## 2026-12-24 · v1.1.0

- 增加参数报告、敏感性分析、扩展效率和最大批量估算。
- 增加跨机拓扑、缓存分页、投机解码与预填充解码分离等场景。
- 完善统一公式、性能拐点及部署规划文档。

## 2026-12-24 · v1.0.0

- 建立 12 个基础算子、单卡 Roofline 模型和中文算子手册。
- 接入解码器计算图、显存预算与带约束的并行部署搜索。
