# IFSim 开发日志

每次更新代码、公式、配置、示例、测试或文档时同步维护本文件。按本地日期倒序排列，同日同版本追加条目。版本号以 pyproject.toml 为准。每条说明改动、影响范围和验证结果，尚未发布的改动标注为开发中。

版本约定为较大的功能版本递增中间位，日常小功能、修复和文档调整优先递增末位，例如 v1.13.0 后的小改动使用 v1.13.1。

## 2026-12-27 · v1.20.1（开发中）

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
- **文档与示例**。新增[联合调度公式与图解](docs/open-pd.md)、[三卡 Qwen 搜索](examples/open_pd.py)、[十组结果](examples/open-pd.csv)和[多租户 Agent 压力算例](examples/open_agent.py)。给定短请求和候选集合下，联合约束通过的最高目标为 60 QPS，1P＋2D 的 P99 为 100.66 ms。结果为理论估算。
- **验证**。新增 18 项专项测试，全量 382 项通过。另回放 40 组随机配置，核对 CLI 的 60 与 80 QPS 边界。MkDocs 严格构建通过，浏览器检查左侧菜单、SVG、8 组公式及 5 个章节链接。

## 2026-12-26 · v1.15.4（开发中）

- **开放流量与长尾长度**。新增 `TrafficConfig`、`Tenant`、`Length` 和 `TrafficResult`。支持泊松、周期突发、固定间隔与截断 Pareto 输入输出。相同种子使用配对时钟和独立长度序列。
- **多租户与过载保护**。按 FIFO、优先级或 token 加权公平顺序补位，支持每实例保留槽、租户活动上限、令牌桶、队列上限、排队超时和过载分级拒绝。逐轮调用通用 Planner 混合批次计算，区分各类未完成原因。
- **弹性实例**。增加独立同构实例扩缩容、从零启动、权重加载共享带宽、空闲回收及卡时成本。区分预热、观测和排空阶段，按种子检查积压、队列变化、损失与租户达标率，支持最大可持续 QPS、有效吞吐和单位成本搜索。
- **文档与示例**。新增 [公式与曲线](docs/traffic.md)、[Qwen3.8-27B 实验](examples/traffic_qps.py)、[配置](examples/traffic.json) 和 [27 组对照](examples/traffic-qps.csv)。在本例三个种子、20 QPS 步长下，固定单卡泊松、固定单卡突发、弹性一至两卡突发分别通过最高 140、80、160 QPS。结果为有限窗口理论估计。
- **验证**。新增 20 项专项测试，全量 364 项通过。核对 CLI 搜索、单请求计算和双实例冷启动分摊，MkDocs 严格构建通过，浏览器核验左侧菜单、10 组公式、SVG 及 5 个章节链接。

## 2026-12-26 · v1.15.3（开发中）

- **随机 Agent 模板**。新增 `AgentConfig`、`Step`、`Tool`。支持概率与工具结果分支、有限动态循环、独立失败、重试退避、单次及组超时、等待指定数量成功、抢先返回和取消。按实际发起次数累计工具费，记录每次尝试与整条任务达标状态。
- **在线缓存**。新增 `online` 淘汰及预取，用已准入路径的指数移动平均预测复用价值。预取只使用已知父前缀和声明的等待时间，沿用缓存及 PD 链路仲裁。
- **通用 Planner**。引入完整任务闭环补位、多种子 Monte Carlo 和按种子整组重采样的 95% 区间。可按任务 P95、P99 点估计或区间上界、达标率、吞吐和成本筛选，对并发、部署及缓存配置联合排序。详细轨迹保留首个种子，合并指标位于 `metrics.monte_carlo`。
- **文档与示例**。新增 [公式及复现命令](docs/agent-mc.md)、[B200 搜索脚本](examples/agent_mc.py) 与[八组候选](examples/agent-mc.csv)。Qwen3.8-27B 短输出合成任务每组 12 个种子、120 条任务，示例约束下按尾延迟点估计或区间上界筛选的最大并发分别为 7 和 4，仅用于理论比较。
- **验证**。新增 20 项专项测试，全量 344 项通过。核对 Python 与 CLI 的并发搜索及区间上界，MkDocs 严格构建通过，浏览器验证左侧折叠菜单、7 组公式和 5 个章节入口。

## 2026-12-26 · v1.15.2（开发中）

- **Agent 请求图与上下文**。新增多父 `parent_ids`，支持并行分支、等待全部返回后汇合、按边采样工具延迟及固定种子回放。首父提供历史，其余父节点按声明顺序贡献输出。按 `context_limit` 预留输出空间，保留固定前缀和最近上下文后重新匹配缓存。
- **未来复用收益**。`policy="future"` 按剩余潜在引用次数和块重算成本选择淘汰与准入。`prefetch_policy="future"` 在工具等待期间预估回读、换出和替换损失，预取与 PD 和计算共享物理资源。该模式使用已知轨迹，属于离线理论评估。
- **任务级 Planner**。按弱连通分量统计任务端到端分布、达标任务吞吐、最终答案吞吐和每达标任务成本。新增 `task_goodput`、`task_latency`、`task_cost` 目标以及延迟、吞吐和单位成本限制。保留单轮 SLO，闭环任务从实际到达时刻计时。
- **文档与示例**。新增 [公式与复现步骤](docs/agent-dag.md)、[Qwen3.8-27B 搜索脚本](examples/agent_dag.py) 和[候选对照 CSV](examples/agent-dag.csv)。本例 1P＋2D 的两种配置并列最高 2.741 任务/秒，2P＋1D 主动预取后吞吐下降。仅为三条合成任务的理论结果。
- **验证**。17 项新增专项测试、全量 324 项测试通过，另回放 100 组随机 DAG。核对 CLI 与 Python 六个候选，MkDocs 严格构建通过，浏览器验证左侧菜单、7 组公式与 5 个章节入口。

## 2026-12-26 · v1.15.1（开发中）

- **链路与内核仲裁**。新增可选 `CacheTopology`，将节点 PCIe、NVLink、RDMA、DRAM、NVMe 和逐卡 HBM 纳入 PD 事件时钟。缓存卸载、分段回读、主动复制、Decode 回传与 PD 传输共享带宽，记录引擎峰值、逐链路流量、重叠及后台排空时间。省略拓扑保留原行为。
- **调度与多轮复用**。Planner 支持最长匹配、预计最快和期限内最长复用三种选择，按 TTFT 余量派发预取并传递依赖优先级。加入热点块主动复制、父子轮次、工具等待、生成 ID 和逐请求预算，已完成的 Decode 整块可回传并参与后续匹配。
- **算例和文档**。新增 [链路公式与 Agent 复用](docs/cache-fabric.md)、[可复现脚本](examples/agent_cache.py) 和[六组对照](examples/agent-cache.csv)。两张 B200 做 P、一张 H200 做 D，四请求示例在 45 ms / 80 ms 约束下最高理论有效输出为 84.35 token/s，限于所列候选。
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
- **文档与复现**。新增左侧折叠章节、逐卡手算和 24 → 16 卡 B200 算例。用 `python examples/reshard_sparse.py` 生成六组理论结果。8 行流式融合将示例 TTFT 从 58.7447 ms 降至 53.3206 ms，含 1.7902 ms 导入。
- **验证**。新增 12 项测试，全量 248 项通过。CLI 和 Python 最优结果一致。MkDocs 严格构建通过，浏览器验证侧栏折叠、五处交叉链接及 8 个公式，无 MathML 错误。未运行 GPU 实测。

## 2026-12-26 · v1.14.6（开发中）

- **分片 KV 迁移**。同构 DP 副本和 EP 位置按 TP、CP、PCP 对应通道传输。按最忙分片估算时延，按所有实际行数累计流量，分别核算量化 scale、滑窗尾页、GDN 状态、源页锁定、目标容量及并发 DMA。
- **嵌套 Split-KV**。在每卡有效 KV Tile 内分区，局部合并保留 FP32 分子、分母和最大值，全局只归一化一次。接入 CTA 饱和度、工作区复用、Graph 签名、动态回放和通用 Planner 搜索。
- **MLA 与 DSA**。支持 PCP 查询分片和 DCP 复用 TP 内压缩历史。计入历史补齐、PCP 输出恢复、吸收式查询、分层 Top-K 及 Softmax 状态交换。滑窗 GQA 暂限独立 CP，异构副本重分片尚未建模。
- **算例与验证**。补充[计算文档](docs/sharded-kv.md)、[复现脚本](examples/sharded_kv.py)和[四组搜索结果](examples/b200-sharded-kv.csv)。新增 12 项组合测试，全量 236 项通过。文档的迁移示例与 CLI 搜索结果已复核，MkDocs 严格构建通过，浏览器验证左侧折叠菜单与 6 处公式。

## 2026-12-25 · v1.14.5（开发中）

- 动态回放按真实候选批次选择 Prefill 算法和 Chunk 上限。计入 CUDA Graph 首次捕获、私有池、页预算和剩余时延，试算不改变已提交状态。
- 新增[五组复现实例](examples/context_scheduling.py)及动态调度测试。修复计数器作用域导致的固定调度回归，全量 224 项通过。另验证跨 DP、多 EP 及两者联合回放。文档内六条 CLI 命令全部跑通，MkDocs 严格构建通过，浏览器检查左侧菜单及 13 个公式无渲染错误。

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
- **文档和示例**。补充[公式与边界](docs/context-parallel.md)、并行维度、统一公式、拓扑、显存、搜索说明和[九组 B200 算例](examples/context_parallel.py)。分别复算 Qwen3-8B 与 Qwen3.8-27B 的 1023 次 Decode。
- **验证**。全量 204 项测试通过，含新增 15 项。CLI 两组固定计划与 CSV 的 TTFT、TPOT 一致，8 卡搜索返回 10 个符合卡数的结果。MkDocs 严格构建通过，浏览器验证左侧折叠菜单和 13 处公式。

## 2026-12-25 · v1.13.6（开发中）

- **CTA 驻留与波次**。新增[驻留计算](src/ifsim/residency.py)，按线程、寄存器和共享内存对齐约束筛选 Tile，输出 GEMM、Grouped GEMM 与分块 Attention 的驻留瓶颈、波数和尾波。
- **SM 抢占**。支持按阶段、层和内核模拟等待当前块结束或暂停保存，分开报告借用方可用时刻、状态读写量和原内核延迟。接入通用 Planner、连续批处理与 CLI 搜索，默认关闭。
- **CUDA Graph 显存池**。按副本和执行形状跟踪独立或共享池高水位，计入静态显存、动态准入和迁移容量检查。试算不提交池增长，图内临时区不重复计费。
- **文档与验证**。新增[公式推导](docs/sm-residency.md)和[单卡 B200 算例](examples/qwen3.8-27b/sm_residency.py)。189 项单元测试通过，九组 CLI 搜索的 TTFT 与示例 CSV 一致。MkDocs 严格构建通过，浏览器验证左侧菜单可展开并访问新页，10 处公式正常渲染。

## 2026-12-25 · v1.13.5（开发中）

- **CUDA Graph**。新增 [CudaConfig 和提交模型](src/ifsim/cuda.py)，静态批次和请求回放支持关闭、仅纯 Decode、全部轮次三种策略。按副本和执行形状记录首次捕获与复用，试算不改变图缓存。普通提交、捕获和回放的暴露时间均为可配置的理论假设，默认零开销。
- **Stream 与 DMA**。区分复制流 FIFO 和两端 DMA 引擎等待，整笔原子分配源、目的端资源。每笔记录接纳、引擎启动与写回时刻，等待和争用分别核算。
- **逐内核资源仲裁**。按模型层序展开计算与通信依赖，逐段核算内核和复制的 HBM、端口竞争，支持公平、计算优先、复制优先三种假设。沿用原版轮平均模式作为对照，多 EP 沿用 Planner 的关键源端。
- **Planner 与文档**。predict、analyze、search、sensitivity 和 CLI 接入 CUDA 参数。新增[公式与示例](docs/cuda-streams.md)、[复算脚本](examples/qwen3.8-27b/cuda_streams.py)、[3 组 Graph 对照](examples/qwen3.8-27b/b200-cuda-graph.csv)和 [12 组流及引擎对照](examples/qwen3.8-27b/b200-cuda-streams.csv)。README 开头及左侧折叠菜单保持原有组织。
- **验证**。新增 [12 项测试](tests/test_cuda.py)，全量 175 项通过。65 组混合轨迹的 73 次迁移通过传输量和时间检查，CLI Graph 搜索与示例结果一致。MkDocs 严格构建通过，5 个公式渲染为 MathML。

## 2026-12-25 · v1.13.4（开发中）

- **多请求并发迁移**。跨 DP 回放支持在途上限，逐笔预留目的端槽位、KV 页和 GDN 状态，写回完成后独立切换请求归属。默认保留单笔在途及计算独立的估算。
- **带宽与计算争用**。新增[资源分配与时间推进](src/ifsim/fabric.py)。按启动、源读、传输、目的写拆分工作，区分卡端口、节点带宽和 HBM。动态分配资源，记录各段速率、复制等待和计算停顿，按实际完成时间更新输出时刻和 SLO。
- **通用 Planner**。predict、analyze、sensitivity、search 及 CLI 支持 max_inflight 和 contention，支持联合搜索并发上限和争用情景。新增[并发迁移公式](docs/concurrent-migration.md)、[四卡 B200 脚本](examples/qwen3.8-27b/concurrent_migration.py)及 [16 组理论结果](examples/qwen3.8-27b/b200-concurrent-migration.csv)。机内两笔迁移共享端口与计算资源时，复制实际占用 0.270700 ms，计算额外等待 0.129270 ms。
- **验证**。新增 [12 项测试](tests/test_fabric.py)，全量 163 项通过。150 组混合轨迹的 167 次迁移通过守恒检查，旧版 14 组算例耗时在浮点误差内一致。CLI 联合搜索的 6 组同配置结果与 CSV 一致。MkDocs 严格构建通过，6 个公式渲染为 MathML。

## 2026-12-25 · v1.13.3（开发中）

- **文档导航**。README 和文档首页以项目简介、快速开始为主，更新记录集中在本日志。左侧一级分组默认折叠，进入文章时展开所在路径。调度页面归入「请求调度」，算子手册按功能分成五组。MkDocs 严格构建通过，Chrome 已验证桌面端五个分组的展开与收起、算子页定位和手机端菜单跳转。

- **跨 DP 调度**。新增[多副本事件回放](src/ifsim/dp_schedule.py)，支持轮询、按预测剩余行分配、独立副本时钟和全局闭环补位，复用原有 EP、混合批次与双时限调度。默认仍按独立 DP 轮询执行。
- **跨副本迁移**。在两个副本的轮次边界试算候选，支持负载均衡和成本感知选择，核算 TP、PP、EP、DP 对应分片的物理位置、链路、HBM、有效 KV 和 GDN 递归与卷积状态。复制完成后转移所有权。
- **异步复制**。两端为传输保留显存，允许独立请求继续计算。按两端计算区间并集统计重叠和暴露时间，保留迁移流的完整等待。当前限制同构副本和单笔在途跨 DP 复制。
- **Planner 与文档**。predict、analyze、sensitivity、search 和 CLI 接入调度参数。新增 [DP 公式与逐轮复算](docs/dp-migration.md)、[两卡 B200 示例](examples/qwen3.8-27b/dp_migration.py)和 [14 组理论结果](examples/qwen3.8-27b/b200-dp-migration.csv)。Qwen3.8-27B 示例传输 179.75 MiB，机内允许完全重叠时总耗时由固定归属的 126.17327 ms 降至 125.83024 ms。
- **验证**。新增 [14 项测试](tests/test_dp_schedule.py)，全量 151 项通过。另用 40 组混合轨迹检查输出数、时序和迁移互斥。CLI 联合搜索与 CSV 一致，MkDocs 严格构建通过，6 个公式渲染为 MathML。已在本地安装 1.13.3，git diff --check 通过。

## 2026-12-25 · v1.13.2（开发中）

- **预测调度**。新增 [ServingConfig](src/ifsim/serving.py)，支持固定先验续估和按副本已完成样本计算条件分位数。预测结果用于 EP 分配、滚动预留和迁移选择，逐轮报告预测及首次预测误差。默认保留已知长度对照和固定源端。
- **运行中 KV 迁移**。同一 DP 副本内每轮最多切换一个 EP 源端，比较负载均衡与成本感知策略。核算有效行、整页容量、量化 scale、TP 分片、PP 阶段、节点内外带宽和两端 HBM。试算联合执行路径，检查容量、进度及截止时间，将复制计入实际回放时钟。
- **通用 Planner**。predict、analyze、sensitivity、search 与 CLI 支持预测和迁移配置，可联合搜索迁移策略和 EP 布局。
- **文档与示例**。新增[公式与第 7 轮复算](docs/kv-migration.md)、[两批请求对照脚本](examples/deepseek-v32/kv_migration.py)和 [9 组理论结果](examples/deepseek-v32/kv-migration.csv)。8 张 B200 的 12 请求示例中，在线预测配合成本感知策略迁移 J，整条轨迹从 177.50857 ms 降至 177.42149 ms。另一个例子显示按负载迁移会增加首批完成时间。
- **验证**。新增 [10 项测试](tests/test_serving.py)，覆盖未来输出隔离、分位数、DP 历史、预留增长、容量拒绝、跨机传输和时限。全量 137 项通过，CLI predict 和 search 已复算。MkDocs 严格构建通过，7 个公式渲染为 MathML。本地安装版本为 1.13.2，git diff --check 通过。

## 2026-12-25 · v1.13.1（开发中）

- **多 EP 持续批处理**。新增[跨卡调度](src/ifsim/ep_schedule.py)，在独立 DP 副本中按 EP 源端维护并发、token 预算、KV 页和抢占状态，按整组共同完成时间核算 TTFT 与逐次输出间隔。多 EP 使用分组 MoE，EP=1 保留单源调度路径。
- **动态专家负载**。支持每轮不等长 token 向量和零输入源端。按前缀总行数生成路由，支持热度序列与热点编号轮转。空闲源端仍可接收专家任务，逐卡统计专家工作区、转换缓冲与峰值显存。
- **请求放置与搜索**。支持 round_robin 和 least_loaded。仅重新分配尚未开始的请求，已运行请求的 KV 保持原卡。predict、analyze、sensitivity、search、CLI 和双时限调度接入新路径。支持限制 EP 规模，联合搜索 EP 策略、专家放置与微批数。混合 EP 规模对照统一使用分组计价。
- **文档与示例**。新增[逐轮公式与调度说明](docs/ep-continuous.md)、[12 请求轨迹](examples/deepseek-v32/ep-arrivals.json)、[复算脚本](examples/deepseek-v32/ep_continuous.py)、[8 组汇总](examples/deepseek-v32/b200-ep-summary.csv)与 [160 轮明细](examples/deepseek-v32/b200-ep-rounds.csv)。固定 B200 TP=2、EP=4、移动热点与交错放置时，轮询和按剩余工作量分配的理论吞吐分别为 175.16 和 278.58 tok/s。该策略使用轨迹中已知的输出长度。
- **验证**。新增 10 项测试，覆盖不等长路由守恒、零输入卡接收、静态一致性、KV 归属、分页抢占、跨源时限、闭环 DP、跨机拓扑、搜索和异常参数。全量 127 项通过，CLI 复算与 CSV 一致。MkDocs 严格构建、5 个公式渲染和 git diff --check 通过。

## 2026-12-25 · v1.13.0（开发中）

- **专家负载与放置**。新增 [MoEConfig 与整数路由模型](src/ifsim/moe.py)，支持热点比例、连续和交错放置。逐微批输出专家行数、源卡到目的卡的路由矩阵、各卡计算时间和最慢卡。未传 moe 时保留原有覆盖模型。
- **Grouped GEMM 与权重**。在[硬件执行模型](src/ifsim/execution.py)中按每个活跃专家的实际行数计算 Tile、Wave 与权重重读。区分全量常驻容量、最慢卡与全组逻辑读取、HBM 和 L2 操作数流量。支持量化、单独专家投影覆盖及共享专家独立计价。
- **EP 通信流水线**。按机内、跨机端点峰值估算 Dispatch 和 Combine，计入路由元数据、排列、逆排列、打包、解包、加权合并与可选启动耗时。按先后依赖计算隐藏和可见通信，预留分发回收缓冲和最忙卡专家工作区。
- **通用 Planner**。predict、analyze、sensitivity、search 与 CLI 可选择分组模型、搜索放置策略和微批数。支持静态、混合批次及 EP=1 持续调度。多 EP 异步到达仍未建模。
- **文档与案例**。新增[公式和复算指南](docs/moe-pipeline.md)、[对照脚本](examples/deepseek-v32/moe_pipeline.py)与 [12 组结果](examples/deepseek-v32/b200-moe.csv)。固定 8 张 B200、EP=8、全局 8 请求、每请求 8192/1024。25% 热点、交错放置、4 微批且允许完全重叠时，理论 TTFT 560.48 ms、TPOT 5.771 ms。合成路由和重叠比例均为情景假设。
- **验证**。新增 10 项测试，覆盖路由守恒和切分不变性、机内跨机端点、非等长分块、权重重读与量化、通信重叠、显存、持续回放、搜索和异常参数。全量 117 项通过，CSV 重跑一致。CLI 固定配置与联合搜索、MkDocs 严格构建、7 个公式渲染及 git diff --check 通过。

## 2026-12-25 · v1.12.0（开发中）

- **DSA 位置排序**。在 Top-K 之后独立计价 index_sort。支持 Bitonic 共享内存排序和四轮 Radix 排序，跳过无需截断及单位置行，分别统计标量操作、分层流量和临时空间。默认 presorted 保留旧结果。
- **随机访存**。在[稀疏位置计算](src/ifsim/sparse.py)中按连续区间、分区和页边界核算额外事务字节。加入可配置的 Gather 延迟与并行段数，和带宽、计算时间取最大值。默认不增加对齐与延迟成本。
- **跨查询融合**。在[潜在注意力模型](src/ifsim/latent.py)中新增 streaming 和 materialized。计入归并暂存、掩码检查与同步等待。跨头复用模式独立生成 dsa_union，主核不再重复归并。串行排序、并集和 Split-KV 缓冲按峰值复用。
- **通用 Planner 与文档**。predict、analyze、sensitivity、持续调度与 CLI 接入新参数。search 支持联合搜索融合方式、行数、Chunk Size 与 KV 分区。新增[公式与使用说明](docs/dsa-costs.md)、[对照脚本](examples/deepseek-v32/dsa_costs.py)和 [10 组 B200 理论结果](examples/deepseek-v32/b200-dsa-costs.csv)。示例中的传输粒度、并行度和延迟均为情景假设。
- **验证**。新增 9 项测试，覆盖排序触发与补齐、逐页事务枚举、延迟瓶颈、共享列表、同步、工作区峰值、量化回放、搜索与参数检查。全量 107 项通过，CLI 逐步计算与 CSV 一致。MkDocs 严格构建、7 个公式渲染和 git diff --check 通过。

## 2026-12-25 · v1.11.0（开发中）

- **滑动窗口 MLA**。支持从模型配置继承窗口或通过 sliding_window 覆盖。统一历史重建、因果分块、索引器扫描、Decode 分区、分组比例因子和缓存容量。静态批次与持续调度均按窗口限制常驻页数。
- **DSA 位置分布**。新增[稀疏位置计算](src/ifsim/sparse.py)，提供 recent、sink_recent、striped 和窗口内 compact 四种确定性布局。按实际绝对位置核算分区查页，保留默认 scattered 保守假设。位置分布均为理论情景。
- **跨查询融合**。同请求同块内按位置并集加载 KV，分别核算有效配对、填充、非空 Softmax 更新、列表合并、掩码和 CTA 共享内存。新增加载行数、节省行数和融合操作计数。默认逐行，Decode 保持独立。
- **Planner 与文档**。predict、analyze、sensitivity、search 和 CLI 接入新参数，可联合搜索融合行数、分区数和 Chunk Size。新增[推导与复算指南](docs/window-fusion.md)、[示例](examples/deepseek-v32/window_fusion.py)和 [16 组 B200 结果](examples/deepseek-v32/b200-window-fusion.csv)。固定 TP=8、8192/1024、窗口 4096、recent 时，16 行融合的理论 TTFT 为 136.29 ms，TPOT 为 1.6597 ms。
- **验证**。新增 8 项测试，覆盖窗口边界、稀疏位置枚举、分区跨页、融合掩码与尾块、缓存重建、量化回放、搜索与非法参数。全量 98 项通过。CLI 联合搜索、MkDocs 严格构建、6 个公式渲染和 git diff --check 通过。

## 2026-12-25 · v1.10.0（开发中）

- **MLA 分块模型**。新增 [latent_cost](src/ifsim/latent.py)，分别计算 Prefill 全量重建和 Decode 吸收投影路径的有效配对、填充、在线 Softmax、压缩缓存读取与多级访存。分区归约使用潜在维度，当前 token 计入可见范围。原 ideal 模式保持兼容。
- **DSA 索引与稀疏读取**。将因果全量打分、ReLU、加权归约、Top-K 比较、位置读取和稀疏主核分开计价。增加 compact 与 scattered 两种位置分布假设，纳入索引键分组比例因子、页表访问和索引临时显存。
- **通用 Planner**。flash、paged、split_kv 支持 MLA 和 DSA，覆盖 predict、analyze、search、分块、混合批次与持续调度。CLI 增加 --dsa-layout，sensitivity 支持 index_top 和 dsa_layout。暂不支持滑动窗口 MLA。
- **文档与案例**。新增[详细推导](docs/latent.md)、[对照脚本](examples/deepseek-v32/latent_backends.py)和 [12 组结果](examples/deepseek-v32/b200-latent.csv)。固定 B200 TP=8、FP8 线性层、BF16 KV 和单请求 8192/1024，逐步核算 1023 次 Decode。16 分区时密集 MLA 对照与 DSA 的理论 TPOT 分别为 1.6306 和 1.6694 ms。
- **验证**。新增 9 项测试，覆盖因果配对、稀疏上限、布局、分组缓存、分区显存、混合批次通信、动态回放、搜索与参数检查。全量 90 项通过。CLI predict、analyze 与 CSV 相符，MkDocs 严格构建及 git diff --check 通过。

## 2026-12-25 · v1.9.0（开发中）

- **Attention 理论模型**。新增 [attention.py](src/ifsim/attention.py)，按因果掩码和滑动窗口计算 FlashAttention 有效位置、填充块、在线 Softmax、分层流量和共享内存容量。PagedAttention 增加逻辑页表与跨页查询，Split-KV 增加 Decode 分区、FP32 临时结果及独立归约。
- **通用 Planner**。predict、analyze、search、sensitivity 和 CLI 支持选择后端、分块、表项宽度与并行度假设。可联合搜索分区上限和 Chunk Size。静态、混合和持续批次共用计价路径，显存检查纳入页表和峰值工作区。默认保留 ideal，GDN 不变，专用分块暂不覆盖 MLA、DSA。
- **文档与示例**。新增[公式和复算指南](docs/attention-backends.md)与 [B200 对比脚本](examples/qwen3.8-27b/attention_backends.py)。单请求 8192 输入、1024 输出逐步计算，按 148 个 CTA 饱和时 8 分区 TPOT 为 7.196572 ms。按 1 个 CTA 饱和时，单层首步以 1 分区最快。均为理论情景。
- **验证**。新增 8 项测试，覆盖分块枚举、页边界、量化比例因子、跨层工作区复用、归约、混合批次、搜索和旧路径。全量 81 项通过。CLI 逐步分析与 CSV 一致，MkDocs 严格构建及 git diff --check 通过。

## 2026-12-25 · v1.8.0（开发中）

- **硬件感知 Roofline**。新增[执行模型](src/ifsim/execution.py)与 ideal、hardware_aware、scenario 三种模式。原理想模式继续作为默认。线性层按 Tile 对齐、寄存器、线程及共享内存筛选候选，计算理论驻留、填充、CTA 和 Wave。占用率仅作诊断。
- **多级访存与条件估算**。区分 HBM、L2 和共享内存流量，支持显式效率、重复读取复用率及可选特殊函数吞吐。内置 H100 SXM 和 B200 SXM 示例假设，可由 JSON 替换。无需 GPU、模型权重或实测数据。
- **通用 Planner**。接入 predict、analyze、search、sensitivity、量化路径、混合批次和双约束调度。可输出每次内核的资源时间、瓶颈、选中 Tile、调用次数与 Decode 采样权重。Attention 和递归本体保留原有逻辑工作量，未模拟专用分块内核。
- **文档与复算**。新增[公式与假设说明](docs/execution.md)、[复算脚本](examples/qwen3.8-27b/roofline.py)、[配置 JSON](examples/qwen3.8-27b/b200-execution.json)、[模式对照](examples/qwen3.8-27b/b200-roofline.csv)和 [Tile 明细](examples/qwen3.8-27b/b200-tiles.csv)。BF16、8192 输入、1024 输出的单请求示例 TTFT 分别为 204.805、261.463、264.566 ms。
- **验证**。73 项单元测试通过，含[执行模型测试](tests/test_execution.py)。复核逐算子计时、混合轮总和与加权 Decode 时间，验证三个 CLI 入口、JSON 配置、MkDocs 严格构建及 git diff --check。仅本地验证，未发布。

## 2026-12-25 · v1.7.2（开发中）

- **容量一致性**。静态 KV 占用改用实际处理的 P + O − 1 个位置再分页。8192 输入、1 输出、每页 16 行的单请求按 512 页计，消除 Qwen3.8-27B 两条路径间 1 MiB 的差异。更新[显存公式](docs/memory.md)及相关回归断言。
- **连续请求敏感性**。sensitivity 读取实际请求数、时间线轮数、峰值字节和目标达标率，支持修改轨迹输入输出长度与截止时间，不修改原始轨迹。新增[分页与扫描测试](tests/test_consistency.py)，64 项单元测试通过。

## 2026-12-25 · v1.7.1（开发中）

- **默认预算**。Python、CLI、调度器和批量搜索统一使用 `max_num_batched_tokens=16384`，每副本每轮由 Prefill 和 Decode 共用。保持显式覆盖和 Python 的 None 取消上限语义。更新[分块文档](docs/chunked.md)与[连续调度文档](docs/continuous.md)。
- **并发复算**。为避免分块后请求异步完成导致补位时间错误，增加可选 `closed_loop=True` 和 `--closed-loop`。更新[并发脚本](examples/qwen3.8-27b/concurrency_8192.py)、[结果表](examples/qwen3.8-27b/b200-concurrency-8192.csv)及[部署案例](docs/search.md)。重放 1 至 10 并发共 550 个请求，9 并发理论输出 976.34 tok/s，10 并发有 1 条首 Token 超限。
- **验证**。62 项测试通过。CLI 默认与显式覆盖、MkDocs 严格构建及 git diff --check 均通过。仅本地验证，未发布。

## 2026-12-25 · v1.7.0（开发中）

- **单卡并发容量算例**。补充[闭环与突发到达对照](docs/search.md)、[按并发生成请求的脚本](examples/qwen3.8-27b/concurrency_8192.py)和 [CSV](examples/qwen3.8-27b/b200-concurrency-8192.csv)。BF16、8192 输入、1024 输出、首 Token 2 秒与间隔 30 ms 约束下，单卡 B200 闭环理论上限 9 并发。逐档扫描 1 至 10，完整重放 90 请求，92070 个间隔均达标。突发到达的 1 并发对照组有 9 条请求首 Token 超限。

- **双约束动态分块**。在[调度器](src/ifsim/continuous.py)增加首 Token 截止时间排序、后续输入分块独立估时与队尾分块调整。优先保障驻留 Decode，按轮保护最早到期的入选输入。仅设置 TPOT 或不设置目标时保留旧策略。
- **通用 Planner**。Python 新增 `target_ttft_ms`，CLI 新增 `--target-ttft-ms`。predict、analyze 报告首 Token 余量、受限时段及双达标率。search 逐请求和逐间隔过滤，保留原有平均值约束。
- **公式与算例**。新增[双约束推导及命令](docs/dual-slo.md)、[三请求轨迹](examples/qwen3.8-27b/deadlines.json)、[复算脚本](examples/qwen3.8-27b/dual_slo.py)及 [CSV](examples/qwen3.8-27b/b200-dual.csv)。B200 理论案例中，19.5 ms / 8 ms 双目标让 C 分为 189 + 67 行，B 的 TTFT 从 19.78774 ms 降到 19.49855 ms，3 个请求全部达标。
- **验证**。59 项单元测试通过，含 [8 项双约束测试](tests/test_dual.py)。另核对 60 组随机轨迹的时间、Token 与缓存预算、两类超限数。三个 CLI 入口已验证，12 组搜索候选中 5 组满足双约束。MkDocs 严格构建及 git diff --check 通过。仅本地验证，未发布。

## 2026-12-25 · v1.6.0（开发中）

- **动态分块**。在[连续批次调度器](src/ifsim/continuous.py)加入每轮时间预算、整图候选试算、整数二分和保留状态的 Prefill 暂停。启用目标后优先保护驻留 Decode，未指定目标时保留原策略。
- **TPOT 约束**。Python 与 CLI 通过 `target_tpot_ms` 和 `--target-tpot-ms` 启用。predict、analyze 提供逐轮选块、超限间隔和达标率。search 排除任一间隔超限的方案，仍支持 `max_tpot_ms` 请求平均值过滤。容量与时间达标分开报告。
- **推导与扫参**。新增[公式及复现步骤](docs/dynamic.md)、[B200 示例](examples/qwen3.8-27b/dynamic_chunks.py)与 [CSV](examples/qwen3.8-27b/b200-dynamic.csv)。8 ms 目标下 D 分为 294 + 219 行，全程 17 个间隔达标，C 的 TTFT 增至 33.35 ms。第 10 轮的临界值经原静态混合批次独立复算。
- **验证**。51 项单元测试通过，含 [8 项新增测试](tests/test_dynamic.py)。另对 60 组随机请求轨迹核对时间、Token 守恒、页预算与超限次数。三个 CLI 入口、六种搜索候选、MkDocs 严格构建与 git diff --check 通过。仅本地验证，未发布。

## 2026-12-25 · v1.5.0（开发中）

- **第 7 轮逐算子拆解**。新增[计算推导](docs/round7.md)、[复算脚本](examples/qwen3.8-27b/round7.py)和 [26 条明细](examples/qwen3.8-27b/round7.csv)。解释共享投影、独立注意力与 GDN 状态、两行 LM Head。固定本轮输入时，串行 14.50231 ms，合批 7.84726 ms。逐项核对 Planner 耗时，43 项测试与 MkDocs 严格构建通过。

- **连续批处理图解**。新增[四请求时间线与第 7 轮推导](docs/continuous-b200.png)和[绘图脚本](examples/qwen3.8-27b/draw_continuous.py)。用 Planner 输出校验 Gate + Up 投影耗时及整轮算子求和，核对 MkDocs 构建后的图片引用。

- **Continuous Batching**。新增[按请求重放的调度器](src/ifsim/continuous.py)。支持异长输入输出、动态到达、稳定排队、轮末释放、持续补位和 DP 轮询分配。可选择先到先服务或优先级调度。
- **抢占与显存**。按请求核算 KV 页、GDN 状态和分块工作区。支持优先级或容量触发的释放与重算，也可预留最终页数并禁止抢占。单请求无法推进时报告不可行。
- **通用 Planner**。predict、analyze 和 search 接受同一份请求轨迹。合并逐行投影、FFN 和通信，按历史长度分别计算注意力与递归。报告逐轮算子耗时、排队时间、重算量、TTFT、TPOT、输出间隔分位数与吞吐。动态模式暂限 EP=1。
- **文档与示例**。新增[公式与自动生成的时间线](docs/continuous.md)和 [B200 四请求轨迹](examples/qwen3.8-27b/arrivals.json)。理论算例中 C 的 TTFT 从 33.35 ms 降至 13.09 ms，B 重算 258 行，吞吐从 187.25 降至 185.45 tok/s。
- **验证**。43 项单元测试通过，含 8 项新增测试。另用固定种子随机生成 50 条轨迹检查 Token 守恒、等待与服务时间。三个 CLI 入口、6 个候选方案、MkDocs 严格构建与 git diff --check 均通过。仅本地验证，未发布。

## 2026-12-25 · v1.4.0（开发中）

- **分块 Prefill**。新增 [schedule.py](src/ifsim/schedule.py)。模型级块长、GDN 内部块长、KV 分页和已命中前缀独立设置。逐轮统计尾块、历史 KV、卷积与递归状态、选行和矩阵权重重读。
- **混合批次**。同轮的前台输入与已有 Decode 请求合批执行共享投影。支持固定历史长度、剩余步数、提前退出及释放预算。已有请求在 Prefill 期间的服务间隔、前台 TPOT 与合计吞吐分开报告。两组内各自等长，未模拟随机到达队列。
- **通用 Planner**。接入 GQA、GDN、MLA/DSA、MoE、混合精度与跨机拓扑。增加逐轮报告、分块候选搜索和最长混跑间隔约束，最大批量按 Token 预算分段搜索。
- **文档和算例**。新增[理论推导与示例](docs/chunked.md)、[B200 分块扫描](examples/qwen3.8-27b/b200_chunks.py)和两份 CSV。单请求 8192 输入分为四轮时，BF16 工作区从 993.5 MiB 降到 248.375 MiB。结果为纯理论估算。

- **验证**。35 项测试通过，包含 [10 项调度测试](tests/test_schedule.py)。严格构建文档并执行手册的 3 条命令和 Python 示例。B200 扫描覆盖 14 组方案、254 轮。单请求与 8 条已有请求混跑，最长间隔限制 20 ms 时，给定候选中 512 Token 的前台 TTFT 最短。

## 2026-12-25 · v1.3.0（开发中）

- **量化与反量化**。新增 [precision.py](src/ifsim/precision.py)。按本地矩阵计算打包、缩放、可选整数零点、尾块和转换工作量。支持带宽下界、片上融合和独立转换。
- **Planner**。接入 NVFP4、FP8、INT8、INT4 和混合精度覆盖。predict、analyze、search、sensitivity 与 CLI 共用算子图。按阶段核算常驻参数、量化数据及最大临时缓冲。保留旧 dtype 简化口径。
- **KV 与报告**。支持 8 位缓存的分组缩放和读写转换，报告增加辅助操作吞吐与耗时、活跃权重和缩放流量。转换吞吐默认用标量峰值近似，允许用户设置。
- **文档与示例**。新增[量化手册](docs/precision.md)。B200 五种精度对比直接使用通用 Planner，重新生成 [1023 步结果](examples/qwen3.8-27b/b200-8192-1024-precision.csv)。融合 INT4 和 NVFP4 平均 TPOT 分别为 1.834961 和 1.990939 ms，与旧带宽下界吻合。
- **验证范围**。新增[精度回归测试](tests/test_precision.py)，覆盖分组尾部、共享权重、混合分片、MoE、缓存精度和两种执行路径。共 25 项测试通过，MkDocs 严格构建通过，并在项目虚拟环境运行了手册中的 6 条 CLI 示例和 Python 示例。数值为理论估算，未做 GPU 实测或模型质量评估。

## 2026-12-25 · v1.2.0（开发中）

- **权重精度对比**。新增 [B200 五种权重精度 TPOT 复算](examples/qwen3.8-27b/b200_precision.py)，逐步核对 BF16 带宽瓶颈并按投影计入缩放字节。CSV 另列保留 BF16 输出头的情形。

- **B200 单请求 TPOT**。补充 [8192 输入、1024 输出的复算脚本](examples/qwen3.8-27b/b200_decode.py) 和逐步、逐算子 CSV。1023 个间隔的平均值与 exact_decode 结果一致，平均 6.774258 ms/Token。

- **推理流程图**。在混合模型页面加入 [B200 逐算子流程图](docs/b200-flow.svg)，按 CSV 标注 22 种算子单次与累计耗时，分别列出两处残差归一化。运行 `python examples/qwen3.8-27b/draw_flow.py` 可重新生成 SVG。

- **硬件库**。对照 AISim 949b38b8 的 15 份系统配置，加入设备短名、节点和机架互联预设。新增 `--system-topology node|rack`。未引入经验校准，缺失标量峰值的假设见[配置说明](docs/config.md)。
- **B200 单卡分析**。新增[复算脚本](examples/qwen3.8-27b/b200_report.py)和[逐算子 CSV](examples/qwen3.8-27b/b200-8192-1.csv)。8192 输入、1 输出、BF16 单请求的 22 个非零算子合计 204.8054 ms，已按算子与 Planner 核对。

- **算子库**。增加 RMSNorm、L2Norm、Fused Add RMSNorm、Gated RMSNorm、Activation、SiLUAndMul、SigmoidAndMul、Softmax、RoPE、Fused QK Norm RoPE、Causal Conv1D、GDN Gate、Recurrent Delta Rule 和 Chunk Delta Rule。Work 增加特殊函数次数和常驻状态字节数。
- **计算口径**。扩展逐元素、归约、查表、带前缀的注意力和 TopK。支持比较 SwiGLU 激活融合前后的流量。旧模型默认沿用 1.1 口径。
- **组合模块**。新增 GDN、Gated GQA、词表并行 Embedding 和 LM Head。支持指定 Prefill 投影行数和可选 Logits AllGather。
- **模型与并行**。加入 [Qwen3.8-27B 文本配置](examples/qwen3.8-27b/config.json)。按实际层序规划 PP，按 TP 切分头和词表。分别核算固定状态、分页 KV 和分块工作区，接入已有跨机拓扑、报告和搜索。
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

## 本地验证

在仓库根目录安装项目和文档依赖后运行以下命令。

```bash
python -m pip install -e . -r requirements-docs.txt
python -m unittest discover -s tests -v
python -m mkdocs build --strict
python -m ifsim analyze examples/qwen3.8-27b --prompt 8192 --output 128
```
