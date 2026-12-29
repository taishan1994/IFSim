# 架构与计算约定

## 八模块架构与源码入口

v2.0.0 按八个包组织实现。旧版顶层模块和 `extensions` 保留兼容导入。下面的链接直接指向各包，表内文件名相对该包。

| 包 | 职责 | 主要文件 |
| --- | --- | --- |
| [Hardware](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/hardware) | 算力、带宽、显存、多级访存、GPU 架构 | core.py、device.py、systems.py、resources.py、execution.py、residency.py |
| [Operators](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/operators) | 形状、工作量、注意力、GDN、MLA、DSA、MoE、量化 | registry.py、kernels.py、blocks.py、attention.py、tree.py、latent.py、moe.py、precision.py |
| [Execution Engine](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/execution_engine) | 编译阶段、Kernel DAG、仲裁、内存生命周期、关键路径 | compiler.py、cuda.py、graph.py、arbitration.py、fair.py、memory.py、lifetime.py |
| [Model](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/model) | 模型结构、层依赖、混合、多模态、投机 | schema.py、architecture.py、graph.py、multimodal.py、draft.py、proposals.py、tree.py |
| [Distributed](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/distributed) | 并行布局、集合通信、物理网络、KV 重分片 | plan.py、topology.py、fabric.py、context.py、context_kv.py、reshard.py、dma.py |
| [Serving](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/serving) | 请求、缓存、合批、弹性 PD、Agent、MPC | router.py、continuous.py、streaming.py、prefix_cache.py、pd.py、elastic.py、traffic.py、mpc.py |
| [Planner](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/planner) | 部署预测、候选搜索、SLO、成本与 Pareto 前沿 | evaluate.py、optimization.py、api.py、engine.py、frontier.py、cli.py |
| [Validation](https://github.com/taishan1994/IFSim/tree/main/src/ifsim/validation) | 解析对照、守恒检查、多种子统计和敏感性 | cases.py、analytical.py、ensemble.py、metrics.py、analysis.py、__init__.py |

### 端到端计价的源码位置

以下路径均相对 `src/ifsim/`。从 `predict` 或 `search` 进入时，先看 [生效策略](work-graph.md)，确认默认、显式覆盖和本次实际使用的能力。定价和搜索都可以用[验收页](acceptance.md)的反例独立复核。

|要追踪的计算|实现模块|公式和示例|
|---|---|---|
|算子为何要读写这些字节、经过多少个阶段|`model/inventory.py`、`operators/access.py`、`operators/substeps.py`|[算子执行明细](operator-ledger.md)|
|哪个 Tile、缓冲区和融合方案胜出|`hardware/cache_state.py`、`hardware/stages.py`、`operators/joint.py`|[访存与内核选择](kernel-choice.md)|
|专家实际分到多少行、跨卡走哪条链路|`operators/routing.py`、`distributed/paths.py`、`execution_engine/overlap.py`|[部署决策与准入](decisions.md)|
|何时能发射、提交和回收|`execution_engine/ownership.py`、`execution_engine/clock.py`、`execution_engine/calendar.py`|[时间与资源](event-resources.md)|
|视觉、LoRA、采样、投机和前缀是否改变可见时刻|`model/inputs.py`、`model/feedback.py`、`serving/packets.py`、`serving/pd_spec.py`、`serving/snapshots.py`|[服务路径](service-paths.md)|
|调度和搜索为何拒绝或选择某个方案|`serving/deadlines.py`、`serving/review.py`、`planner/pricing.py`、`planner/billing.py`、`planner/screening.py`|[搜索与统计口径](decision-search.md)|
|时钟、显存、吞吐与约束能否复核|`validation/contracts.py`、`validation/workload.py`、`validation/blind.py`|[八路径验收](acceptance.md)|

### 一次推演如何跨模块执行

1. Planner 枚举卡数与布局，扣除独立 Draft 池的最大库存。Serving 生成请求与到达，Model 选择实际候选树。
2. Operators 把每批请求展开为算子，Distributed 确定分片和通信。Hardware 提供独占服务时间与资源需求。
3. Execution Engine 推进计算和复制事件。Serving 只在依赖完成后推进上下文，回收 KV 并重新合批。Planner 汇总可行性、成本及吞吐。
4. Validation 以时间线核对理论结果。多种子仿真的 timeline 只保留一个代表种子，整体分布查看 metrics.monte_carlo。

在仓库根目录运行以下示例，使用六卡合成部署检查阶段依赖、输出、回滚、服务量及资源上限。sensitivity 固定其余配置，仅改变页长。

```python
from examples.adaptive_tree import model, options, result
from ifsim import predict
from ifsim.validation import audit, sensitivity

print(audit(result))
print(sensitivity(predict, model, result.plan, options, "block", [1, 2, 4]))
```

### 从 1.x 升级

已有的 `from ifsim import Model, Plan, predict, search`、`python -m ifsim` 和命令行入口继续工作。旧模块引用与新实现指向同一批对象。请在开发新功能时直接导入所属包。同名的 `ifsim.attention(...)` 是叶子算子，`from ifsim.attention import AttentionConfig` 仍然可用。

一次预测只构造一份部署资源和层图，`execution_engine.compiler.compile_phase` 绑定本次的量化策略、算子缓存和内存记录。静态、分块与动态请求共用这份计价程序。静态默认按串行累加，启用内核跟踪可查看 DAG，连续流水通过内核或阶段事件生成时间线。不同计时路径保留各自对并行和开销的假设，不能把串行时间与事件时间相加。

在根目录运行 `python examples/planner/architecture_v2.py`，可复核形状、资源估算、布局、DAG、预测和审计。完整历史实验参数见 [Planner 理论模型扩展](extensions.md)。

## 数据流

```text
形状、精度、局部路由
         ↓
  kernels.py  →  Work(FLOPs, HBM 字节, 链路字节)
                       ↓  .on(Hardware)
                   Estimate
                       ↓  serial_seconds
                   串行阶段耗时
```

1. **算子层**只统计一张卡实际承担的工作。调用方先完成 TP、EP 等分片，再传入局部维度。
2. **硬件层**提供 tensor、scalar（FLOP/s）、hbm、link（Byte/s）。分开保存硬件和工作量，便于用相同输入比较不同 GPU。
3. **估时层**对每个算子计算三项时间，假设资源可理想重叠，取最大值。内部使用秒，结果的 `us` 为微秒。
4. **组合层**对串行算子逐个取最大值后求和。多卡同步阶段应取最慢卡的时间，不能把所有卡的耗时相加。

## 1.2 状态和特殊函数

`kernels.py` 同时导出 `hybrid_kernels.py` 的算子。`Work.state_bytes` 描述常驻容量，状态读写已包含在 `hbm_bytes` 中。`Work.special` 按名称记录特殊函数和比较次数，未指定对应硬件吞吐时不参与耗时计算。详见[混合模型](hybrid.md)。

## Roofline 模型

```text
计算时间 = FLOPs / 峰值算力
访存时间 = HBM 字节 / 显存带宽
通信时间 = 链路字节 / 单向带宽
单算子时间 = max(计算时间, 访存时间, 通信时间)
串行总时间 = Σ 单算子时间
```

对同时建模计算和访存的算子，算术强度为 FLOPs / HBM 字节。H100 BF16 的分界点约为 295.2 FLOP/Byte（989 ÷ 3.35）。强度更低时访存时间更长。

## 硬件与精度

内置 H100 使用 [AISim H100 SXM 参数](https://github.com/ai-dynamo/aisim/blob/949b38b8/python/aisim/src/aisim_core/systems/h100_sxm.yaml)。下例切换至 FP8 峰值，并用统一的单字节矩阵估算。

```python
from ifsim import Hardware, gemm

gpu = Hardware(tensor=1978e12, scalar=67e12, hbm=3.35e12, link=450e9)
print(gemm(128, 4096, 4096, width=1).on(gpu))
```

width 只改变存储量，算力由 Hardware 决定。混合精度可为不同算子分别传入硬件配置。单个 GEMM 使用统一宽度，无法描述 FP8 输入和 BF16 输出混存。

## 组合示例

下面模拟每卡 32 个 Token 的局部输出投影、四卡归约及残差相加，依次执行。

```python
from ifsim import H100, gemm, collective, elementwise, serial_seconds

projection = gemm(32, 4096, 1024)
sync = collective("all_reduce", 32 * 4096 * 2, 4)
residual = elementwise(32 * 4096, inputs=2)
print(serial_seconds(H100, projection, sync, residual) * 1e6)
```

如果投影受计算限制而归约受通信限制，先合并工作量再取最大值会漏掉串行等待。若后端融合了残差操作，应先扣除省去的读写。

## 范围与扩展

V1.0 还提供从配置到部署搜索的路径。底层 Work 由两条路径共享。

| 模块 | 输入 → 输出 |
| --- | --- |
| [config.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/config.py) | HF JSON、硬件参数、并行度 → Model、Device、Plan |
| [blocks.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/blocks.py) | 当前卡形状 → 算子序列、常驻参数量 |
| [planner/evaluate.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/planner/evaluate.py) | 逐层模型 → 各阶段显存、TTFT、TPOT 和全局吞吐 → 可行解排序 |
| [命令行](search.md) | predict / search → 表格或 JSON |

静态批次估算未加入请求调度、启动延迟、利用率校准和排队时间。

新增算子时，在 `operators/kernels.py` 返回 Work，在 `operators/registry.py` 注册形状函数，并从顶层导出公开 API，再添加同名文档页和导航。文档构建会从示例提取字面参数，调用当前函数并嵌入结果和源码。

[核心实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/hardware/core.py) · [AISim SOL 定义](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/base.rs#L54)

## v1.21.0 Hardware 统一资源接口

`Resources.resolve(device, mode, profile, scenario)` 将设备、执行配置和效率假设绑定为一个只读对象。`capacity` 用字节，`compute(dtype)` 用每秒运算量和字节数，`estimate(work)` 返回微秒。理想模式使用 Work.on，硬件感知模式使用 Tile、Wave、L2、共享内存和驻留模型。Planner 的算力和显存检查统一使用此接口。

## v1.22.0 Operators 算子注册与形状推导

`operators.registry.REGISTRY` 按名称管理算子。`infer(*args)` 返回主输出形状和 Work，`estimate(resources, *args)` 返回主输出形状和估时。比如 GEMM 的 (3,5,7) 表示 M、N、K，输出 (3,5)，工作量 210 FLOPs。混合精度投影在模型展开时通过同一注册表计费。复合 MLA、DSA、MoE 和量化策略保留独立的组合函数，调用各自的叶子算子。

## v1.23.0 Execution Engine 统一内核、资源和内存

`execution_engine.cuda.Program` 生成有序内核。静态 `cuda={"kernel_trace":True,"arbitration":"kernel"}` 在 submissions 中同时提供 program 和 dag，后者按模型依赖给出事件时间与关键路径。串行图不包含 host 提交开销。显式并发图按 deps 和 stream 约束推进。DAG、动态 PP 和迁移共用 arbitration 的最大最小公平分配，memory 负责常驻、KV、临时区与阶段峰值，lifetime 以半开区间处理别名。

## v1.24.0 Model 统一层描述与图生成

`model.graph.compile_model(model, plan)` 按模型顺序生成层节点和前后依赖。每个节点记录模型形状、路由属性、PP 级和计价模板。不同量化覆盖、抢占点、自定义几何单独分组。相同模板仅计价一次，再按真实顺序展开。五层 PP2 切分为 3+2。模型层负责 Dense、MoE、混合、视觉和投机策略，底层乘法与访存交给 Operators。

## v1.25.0 Distributed 布局与物理网络

`distributed.plan.Plan` 定义 TP、PP、DP、EP、CP、PCP 和 DCP。`Topology.placement(plan)` 在生成通信成本前统一校验跨节点对齐，返回物理步长。`traffic` 划分机内与跨机字节。物理 Fabric、分布式稀疏计算、分片 KV、重分片及缓存网络共处 Distributed。示例中 TP2、CP2、PP2 在每节点 4 卡时，一级流水传输的全部 32 字节跨节点。

## v1.26.0 Serving 请求路由与缓存管理

统一的 `serving.router.route` 根据输入选择开放流量、Agent、PD/前缀缓存、连续请求或静态模式。上层场景可以携带子请求，路由按此前优先级选最外层。Continuous 复用模型编译后的成本回调，不重复执行静态整批。所有排队、按页分配、迁移、抢占、弹性角色、工作负载与 MPC 实现均已归入 Serving。

## v1.27.0 Planner 部署搜索、SLO 与成本前沿

`planner.evaluate` 负责一次预测，`planner.optimization` 枚举可行布局，`planner.frontier` 计算多场景的非支配解。静态、连续请求和开放流量分别使用对应的时间与业务量。连续请求的每请求成本为总占用毫秒 × 两池卡数 × 单卡时价 / (3600000 × 总完成请求数)，多种子先汇总时长与数量。默认按库存全额计费，延迟维度使用请求 P99。实验处理器由 planner.engine 的显式模块表分派。

## v1.28.0 Validation 解析对照、守恒与逐种子审计

`ifsim.crosscheck` 对齐静态、连续和混合角色的同形状请求。`validation.audit` 对静态检查资源与时间合法性，普通连续请求检查 token 数量和次序，streaming 额外校验依赖、阶段服务量与资源上限。在多种子 experiment 添加 `audit=True`，将每次运行的检查摘要写入 monte_carlo.audits。`validation.sensitivity` 固定其他配置逐个扫描参数。`tests/api_v12040.json` 保存升级前公开签名和六个数值算例。

## v2.0.0 统一编译与历史迁移完成

`python examples/planner/architecture_v2.py` 展示八模块联合调用。Planner 负责组装资源、层图、策略和 Ledger，Execution Engine 统一编译阶段成本，服务场景通过同一计价回调获取内核程序。历史根模块、extensions 文件和命令行入口保留转发，内部实验按模块所有权分派。迁移无需改写原有 predict、search 参数，也不要求实测数据。默认串行路径、显式 DAG 和事件流水仍按各自的调度假设运行。
