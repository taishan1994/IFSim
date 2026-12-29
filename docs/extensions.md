# Planner 理论模型扩展

本章按版本展示可复核的计算路径。示例从仓库根目录执行，所有时间单位均为 ms，带宽以十进制 GB/s 表示。计算依赖显式参数，不需要 GPU 实测。

```python
from ifsim import DEVICES, Model, Plan, predict, analyze, search
m = Model.from_hf("examples/models/qwen3-8b")
p = Plan(batch=4)
r = predict(m, p, prompt=128, output=16, token_slo={"max_itl_ms": 30})
print(r.extensions["tokens"])
```

## 如何选择入口

`python examples/serving/streaming_joint.py` 同时验证逐层配置、在线预测、自动 CP、抢占、迁移、外部前缀和常驻背景。后半段演示同一微批内的逐请求投机。

运行 `python examples/planner/planner_joint.py` 可复核不排空流水、独立接受路径和逐层混合并行三个算例。

| 任务 | 参数 | 查看结果 |
| --- | --- | --- |
| 静态预测、分析与搜索 | `experiment`，可加 `review_decode` | Prediction 的 `extensions` 和各阶段增量 |
| 连续批处理 | `requests` 搭配 `experiment.pipeline.microbatch_size` 或 `experiment.graph` | 每轮 timeline 的 pipeline 或 graph |
| 逐层连续合批 | 可组合 architecture.layers、requests、decode_batch、kv_source | metrics.architecture、background、reshard |
| 请求级投机 | speculation.request_paths，可搭配 pipeline.batches | extensions.speculation.paths 和 pipeline.token_ms |
| 静态、连续批处理、PD、开放流量 | `token_slo` | 静态看 extensions，动态看 metrics，逐种子模式另看 by_seed |
| 静态与开放流量搜索 | `frontier` | 同一部署在各情景下的结果和支配关系 |

静态扩展按原账本加减耗时。原始算子明细仍作为对照，通用 Decode 增量按每步相同处理，单独生成时间线的模块以其报告为准。不同模块不能重复替换同一阶段的同一算子。pipeline 和 speculation 可按 v1.20.4 的同步策略或 v1.20.8 的独立路径组合。开放流量和 PD 支持分阶段依赖图，见 v1.20.2。

在已安装当前版本的环境里，从仓库根目录运行以下命令。

```shell
ifsim analyze examples/models/qwen3-8b --device b200 --batch 4 --prompt 128 --output 16 --experiment examples/planner/graph-lifetime.json --review-decode
ifsim search examples/models/qwen3-8b --device b200 --cards 1 --batches 1 2 4 --prompt 128 --output 16 --frontier examples/planner/frontier.json
```

第一例的关键路径经过 projection 和 attend，额外峰值为 1 MiB。第二例在基准、长输入和替换设备三个情景下比较批量 1、2、4。文件中的 500 W 和每卡每小时 5 个货币单位均为示例假设。替换设备会改变多项规格，不能把全部差异归因于带宽。

## v1.15.10 统一 Token 指标

向 predict 或 search 传入 `token_slo={}`。静态同步批次按一条代表序列逐步计算，结果在 `extensions.tokens`。连续批次、PD 和开放流量按完成的模型请求统计，结果在 `metrics.tokens`，开放流量按到达窗合并种子。原有任务级 good_qps 仍按完成窗计数。

| 约束 | 定义 |
| --- | --- |
| mean_ttft_ms | 平均首 token 等待时间 |
| mean_tpot_ms | 每请求 (末次−首次)/(O−1) 再求平均 |
| max_itl_ms / p99_itl_ms | 所有相邻 token 间隔的最大值或最近秩 P99 |

另报首间隔、P95 和按间隔数加权的均值。输出 1 不贡献间隔。新约束仅过滤结果，不修改旧的调度截止时间。

## v1.15.11 逐步复核与搜索诊断

静态 predict 指定 `review_decode=True`，或 search 传入 `candidate_log=[]` 并保留该列表。每个实际求值的候选在过滤前逐步计算，按滑窗和分页边界归集，另算中点相对误差。`decode_review` 记录各段及均值，日志标记基础时延、显存与配置错误。采用全量复算作为保守策略，复杂度随输出长度线性增加。

## v1.15.12 跨入口对照

`ifsim.crosscheck(m, prompt=32, output=4)` 以相同硬件、单请求、无前缀共享条件运行静态逐步、连续批处理和单 H。`snapshot` 记录配置与种子，`deltas_ms` 比较首 token 和步均值，`aligned` 同时检查输出间隔数与绝对误差。该基准用于同条件回归，真实异构部署无需强制对齐。

## v1.16.0 统一依赖图与资源仲裁

静态 predict、analyze、search 使用 `experiment={"graph":{"prefill":[{"id":"copy","ms":2,"load":{"hbm":1}}]}}`，命令行使用 --experiment JSON文件。报告位于 extensions.graph。prefill 和 decode 可分别设置。节点提供 deps、stream 与资源占比 load；operator 可引用阶段账本中的 GEMM、Attention 或通信项并替换原耗时，不得重复引用。未引用的项目仍串行，显式 ms 为附加工作。默认图按原账本串行展开。独立节点按共享容量最大最小公平推进，输出资源忙时、含争用的完成时间及依赖关键路径。图粒度是汇总算子或用户拆分的事件，动态计时见 v1.20.2。

## v1.16.1 分配生命周期与峰值显存

`experiment={"lifetime":{"allocations":[{"storage":"kv","bytes":1025,"stage":0,"start":0,"end":3}]}}`。起止可填毫秒或 graph 节点名。同一 stage 内同 storage 共享引用，写时复制与迁移目标使用新 storage，按半开区间先释放再申请。按 alignment 向上对齐，输出碎片、峰值时刻及首次新增分配越界。默认叠加在原容量上，完整提供工作区时间线时可用 replace_workspace=true 替换静态 activation。权重、KV、图池与预留仍保留。

## v1.16.2 缓存局部性与融合

`experiment={"locality":{"l2_bytes":96,"kernels":[{"writes":{"x":64}},{"reads":{"x":64}}]}}`。整张量全相联 LRU，写穿，超容量对象旁路。spill_bytes 按读写两次；fuse 只消去唯一相邻消费者的中间读写。buffers≥2 时按等长 tiles 对计算和搬运隐藏 (tiles−1)/tiles 的较小者，检查 buffers×tile_bytes ≤ smem_bytes。可指定 phase 和 replace_ops 替换原账本，否则作为附加工作。

## v1.16.3 逐张量格式与跨精度传输

`experiment={"formats":{"tensors":[{"name":"K","shape":[17,2],"source":"bf16","wire":"int4","target":"fp8"}]}}`。可为 K、V、权重分别给出本地矩阵，复用 Quantization 的分组、打包和 scale 规则；alignment 按矩阵对齐。两端各取访存和转换最大值，中间加线路时间。按每元素一次缩放、可选零点与解包估算。resident 只用于新增驻留，per_token 指每个 Decode 步重复。原矩阵乘法精度仍由 quant_overrides 控制。

## v1.17.0 PP 微批流水与回依赖

Plan 的 pp=3、batch=4 时，`experiment={"pipeline":{"batches":[1,1,1,1],"prefill":[2,3,5]}}` 首轮历时 25 ms。省略时间数组则按每种微批重新调用 Planner，从内核轨迹按阶段累计含传输的服务时间。阶段 FIFO，前一 token 离开末段后下一步才进入首段。输出气泡、排队、各微批 token 时间及按层负载最小化的建议分界。建议不自动改动权重放置，显存沿用原整批预算。TTFT 为末微批首轮完成，token_slo 按实际微批展开。

连续批处理按轮重算各微批的真实形状。每个微批在某阶段的开始时间取上一阶段完成时间与该阶段可用时间中的较大值。调度器使用末微批完成时间决定下一轮补位和超时，从 v1.20.3 起逐微批提交 token。ops_ms 为串行工作量，ms 为流水耗时。保留整轮显存预算。支持 TP、PP 与 EP，具体限制见 v1.20.3。

```python
from ifsim import Request
r = predict(m, Plan(batch=3, pp=2, tp=2),
            requests=[Request(str(i), 128, 4) for i in range(3)],
            experiment={"pipeline": {"microbatch_size": 1}})
print(r.timeline[0]["pipeline"])
```

## v1.17.1 物理链路与联合路由

`experiment={"network":{"links":{"nic":10,"switch":20},"flows":[{"id":"kv","bytes":10000000,"paths":[["nic","switch"]]}]}}`。用有向资源名表达 NUMA、PCIe、NIC 和交换出口，反向独立带宽需单独命名。每条流按最慢链路定峰值，在每一跳占用峰值与该跳容量之比。对 TP、EP、CP、KV 等显式流的备选路径进行笛卡尔枚举，选取公平仲裁下最短完工时间。可用 deps、stream、startup_us 描述集合通信各轮，replace_ops 指定被替换的阶段项。路径数量宜小。

## v1.17.2 专家容量与副本选择

`experts` 输入 routes[源卡][token][有序候选专家] 和 replicas 列表 [专家,目标卡]。每副本容量为 ceil(系数×总分配数/专家数)，选择最轻负载副本，超限 drop 或按候选顺序 reroute。对最慢卡按活跃权重、处理行数与收发端点重算阶段时间，cold 可加入副本复制时间。适用 BF16、PP=1、每层相同路由、无共享专家的基础 EP 模型，额外权重按单卡峰值保守计入。

## v1.18.0 采样与用户可见延迟

`experiment={"output_path":{"top_k":32,"top_p":0.9,"tokenize_tps":32000,"cpu_cores":8,"rtt_ms":2,"network_gbs":1}}`。按词表扫描、log₂K 比较及可选归一化估计采样；top_p 给出截断场景，合并局部候选按 K 估算。CPU 按请求波数计分词和反分词，queue_ms 为给定等待。GPU 逐步依赖已选 token，CPU 和出口可与下一步重叠。stream_tokens 控制合并发送，输出 logits、服务端 token 与用户可见时钟，关闭 sample 和所有附加项回到原模型。

## v1.18.1 投机生成与有限输出回滚

`experiment={"speculation":{"k":3,"acceptance":[0.8,0.6,0.4],"heads":2}}`。独立 draft 传 Model 字段映射，默认同规模副本，或用 heads 表示额外线性预测头。按条件接受率乘积得到各前缀概率，用有限长度递推截断最后一轮。Verify 由 Planner 以代表历史和候选节点数加一重新计算。tree 指每层候选数，按稠密因果上界计费，非精确树掩码。拒绝节点释放临时 KV，rollback_us 按节点计。accepted 指定逐轮接受数可还原具体轨迹；概率模式的间隔来自期望释放时间，不能解读为实测尾分布。

## v1.19.0 逐层组合与参数审计

`experiment={"architecture":{}}` 输出原模型层类型和各段参数存储。layers 指定与层数等长的列表，每项包含 attention（gqa、gated、gdn、mla、dsa）和 ffn（dense、moe）。geometry 给局部维度，experts 给专家数、top 和 expert_dim。从 v1.20.5 起按层生成原生算子，支持分阶段、分块和量化，详细例见测试 test_architecture 和 test_architecture_stages。

## v1.19.1 视觉输入、适配器与共享权重

`multimodal` 可设置 vision（height、width、patch、hidden、layers、merge），按图像网格向上取整。视觉塔每层按 12d² 权重、全注意力及线性投影计算，合并后的图像 token 加入文本重新调用 Planner。adapters 按 id、rank、requests 分组，低秩双矩阵每行 2r(K+N) FLOPs。models 列表用 tensors 的共享 id 和 bytes 去重，首次导入 cold 权重按 load_gbs 加载。扩展覆盖额外模型常驻与加载，不模拟多模型并发执行。

## v1.20.0 多类负载预测与独立验证

`MPCConfig(class_aware=True, decode_lag_windows=1)` 按租户分别更新到达预测和误差上界，提示长度在到达时更新，输出长度在根任务结束后更新。类初值用固定租户形状或全局代表值。按各类隔离耗时累加需求，延后 Decode 需求，跨越规划期的部分压到末窗避免丢失。延迟基准取各类最大值。`search(...,traffic=cfg,holdout_seeds=[31,32])` 要求与训练种子不相交；独立回放后保留两组均达标的配置，维持原排序，另报 holdout。

## v1.20.1 情景区间与成本前沿

`search(m,1,batches=[1,2,4],frontier={"cases":{"long":{"prompt":2048}},"watts":500,"hourly":3})`，CLI 可用 --frontier。对每个情景重新筛选，取可行候选交集。最大化最差请求吞吐，最小化最坏延迟、单位卡毫秒和已配置的成本、焦耳数。静态用整批请求，开放流量用达标任务与任务 P99。功耗按每卡常数乘占用秒，未指定不输出。only=false 保留被支配点。frontier 报告 samples、ranges、相对基线的绝对差和吞吐排序翻转情景。区间仅覆盖指定假设，不是置信区间。相同计划出现多种无法区分的次级配置时需固定该轴。

## v1.20.2 动态批次执行依赖图

在 requests、PD、Prefix、Agent 和开放流量共用的轮次计费入口传入 `experiment={"graph":{"prefill":[{"id":"dma","ms":1}],"decode":[],"mixed":[]}}`。各 EP rank 先按真实 lane 形状计价，再把命中的 operator 总时长替换为共享资源 DAG 的完工时间，最后取最慢 rank。未配置的阶段保留原时钟，混合轮不重复套用纯 P 或 D。显式 ms 是新增事件。连续批次 timeline 和启用 trace 的 PD 事件含 graph，ops_ms.graph_delta 为净增量。逐层 PD 的 DMA 仲裁按调整后的轮长等比例映射原内核边界，未推导单个辅助节点的 HBM 字节。

## v1.20.3 连续流水逐微批提交与 EP 屏障

`experiment={"pipeline":{"microbatch_size":1}}` 配合 requests 使用。每个微批从各 EP 源最多取指定条数，保留整轮 KV 页，重新分配专家并按阶段取各 rank 最大耗时。设阶段服务时间为 t，完成时刻 F(i,s)=max(F(i−1,s),F(i,s−1))+t(i,s)。请求实际发出时间为整轮结束减去末微批和该微批的完工差，TTFT、ITL 与违约记录均使用该时间。timeline 内 pipeline.release_ms 是相对流水起点的偏移，expert_groups 给出分组路由。默认排空后补位。设置 streaming=True 可使用 v1.20.7 的事件调度。支持整轮 CUDA Graph 提交，关闭串行 kernel_trace、copy_streams 与 dma_engines。

## v1.20.4 PP 与投机解码共用验证时钟

以 batch=3、pp=2 为例，传入 `experiment={"pipeline":{"batches":[1,2]},"speculation":{"k":2,"acceptance":0.7}}`。先计整批 Draft 初始化，再流水执行目标 Prefill。每个可达深度 h 用 1+Σwidth 个查询重新生成 Verify 各阶段内核，按微批流水排队。每轮时间为整批提议耗时 + Verify 末微批完工时间 + 拒绝节点数 × rollback_us/1000。所有微批共享接受路径，验证结束后同步提交，首 token 则按各自 Prefill 完工时间可见。verify_flows 记录各深度的局部事件，pipeline.token_ms 是期望释放时刻，概率输入下的分位数仅描述期望时间线。需要确定性路径时指定 accepted。

## v1.20.5 逐层架构原生计费与并行量化

`experiment={"architecture":{"layers":[{"attention":"gqa","ffn":"dense"},{"attention":"gqa","ffn":"moe","experts":{"experts":4,"top":1,"expert_dim":128}}]}}` 用于两层模型。可与 Plan(tp=2,pp=2,ep=2)、B200、quant="nvfp4"、kv_dtype="fp8" 和 prefill_chunk_size=8 一起使用。各层在实际 chunk 与历史长度下生成算子，再由 Planner 按 quant_overrides、EP 分派及 TP 集合通信计价。各 PP 段按连续层分配。段权重按 payload、scales、zeros 累加，KV 和 GDN 状态按层求和，临时区取段内最大值。layers 数组给出每层归属、算子参数、物理存储、缓存字节及 Prefill 时间。从 v1.20.9 到 v1.20.11 依次接入 CP、Grouped MoE 和 CUDA Graph 池。v1.20.16 至 v1.20.18 继续覆盖连续请求、背景 Decode 和外部 KV。

## v1.20.6 从理论输入推导接受率、命中率与能耗区间

在根目录运行以下示例。

```shell
ifsim predict examples/models/qwen3-8b --device b200 --batch 3 --pp 2 --prompt 6 --output 7 --block 2 --experiment examples/planner/spec-pp.json
```

- **接受率**。assumptions.distributions 给出每个深度在前序全部接受条件下的目标分布 p 和草稿分布 q。标准拒绝采样的条件接受率为 Σ min(pᵢ,qᵢ)。示例给出 0.75、0.5，两步都通过的概率为 0.375，未截断时每轮平均提交 2.125 个 token。数组是合成的同词表概率，不代表该模型的实际预测。
- **前缀复用**。assumptions.cache.history 逐条访问完整块，以父前缀和当前块共同标识内容，按 LRU 淘汰。capacity 是块数。current 从头连续命中并保留所需 logits，示例两块容量下命中 2/6。静态批次复制相同的目标模型命中条件，草稿冷启动。只模拟当前查询前已驻留的前缀，不为旧请求保留额外显存。
- **能耗**。search 的 `frontier={"watts":[100,400]}` 假设每卡平均功耗位于给定区间。按每请求卡秒数区间乘功耗上下端点，得到焦耳区间，样本列按上端计价。若未给功耗，保留 joules_per_watt 系数，不填实际焦耳。可以用 cases 替换完整 experiment，逐个比较缓存容量和候选分布。区间覆盖输入情景，不包含未给定的工作负载。

## v1.20.7 不排空的 PP 连续调度

`predict(m, Plan(pp=2,batch=4), requests=trace, experiment={"pipeline":{"microbatch_size":1,"streaming":True}})`。每个副本维护各阶段可用时刻 F，按到达、首段释放和末段完成事件推进。微批每段起点为 max(上一段结束,F)，按各 EP 源重新计价并取阶段最大值。首段可用即可接入其他就绪请求。相同请求的后续 chunk 或 token 必须等该请求离开末段。timeline 中的 pipeline.events 使用绝对毫秒，metrics.pipeline 给出最大在途微批数和阶段忙时。DP 活跃时长按区间并集合计。默认 streaming=False 保留轮末补位。

默认已知输出长度，按完整 KV 页预留。支持分块、闭环、TP、EP 与 CUDA Graph，SLO 用于排序和结果过滤。在线预测、自动 CP、抢占和动态迁移见 v1.20.12 至 v1.20.14。流水时间线不启用串行内核重放。

## v1.20.8 投机解码各微批独立接受路径

`experiment={"pipeline":{"batches":[1,2]},"speculation":{"k":2,"seed":7,"paths":[{"accepted":[1,2,1]},{"acceptance":[0.7,0.4]}]}}` 适用于 batch=3、output=8。每个微批给定逐轮接受数或逐深度条件概率，后者用 seed 与微批序号生成独立可复现的样本。每轮剩余 R 个输出时，深度取 min(k,R−1)，接受 a 个则提交 a+1 个。按本微批已提交长度重算草稿 Decode 和目标 Verify。拒绝节点回滚占用末段。各微批独立返回首段，按就绪时刻竞争同一组 PP 阶段。支持 MTP heads 和树宽上界，省略 paths 时沿用同步期望模型。

speculation.paths 给出逐轮提交和回收，pipeline.token_ms 给出各微批实际模拟时刻。整批输出吞吐为请求数 × 输出长度 / 最晚完成秒数。整批 TTFT 取最慢首 token，token_slo 按微批大小加权。概率路径是单种子样本，使用 paths 时同一微批内共享路径，v1.20.15 新增 request_paths 可逐请求设置。草稿和验证共享各阶段，草稿模型需兼容相同并行度，临时 KV 按全批最大树宽总行数保守预留。

## v1.20.9 逐层架构与 CP、PCP、DCP

`predict(m, Plan(cp=2,pp=2), experiment={"architecture":{"layers":layers}}, attention_backend="split_kv",kv_splits=2)`。按各层几何校验 KV 复制和 DCP 整除。GQA 用 Ring 或指定布局，MLA、DSA 和窗口层按位置分片，GDN 可用 handoff 逐段传状态。若有专家、潜变量、窗口或常规递归层，整段沿用原生保守策略复制稠密投影，否则按 CP×PCP 划分。KV 每卡块数为 ceil(有效上下文/(block×CP×DCP))，逐层累加，页表每阶段只计最大一份。layers 中 dense_ranks 和 kv_ranks 区分两种并行度。

## v1.20.10 逐层 Grouped MoE 与 CP 联合计费

对上文 layers 中的 moe 层设置 `experts={"experts":8,"top":2,"expert_dim":128}`，在 predict 或 search 同时指定 `moe={}`、`Plan(pp=2,ep=2,cp=2)` 或对应搜索轴。每层独立生成分组 GEMM、Dispatch 与 Combine 账本，定价缓存键包含该层几何、量化、路由与形状。常规 CP 的专家层按复制的稠密输入计价，单个 EP 组每个 Prefill chunk 的总分派数为本地 token × EP × 该层 top。分片 handoff 使用本地分片行数。各 rank 接收行数与分派数求和一致。每层 expert_chunks 记录分派、各卡接收量、工作区和不可隐藏的通信，expert_workspace_bytes 取该层最大临时需求。

## v1.20.11 逐层架构联合 CP、Grouped MoE 与 Graph 私有池

在逐层配置上同时传入 `moe={}`、`cuda={"cuda_graph":True,"graph_pool":"private"}` 以及 CP、PP 和 EP 并行度。每次提交记录各层的量化临时区、注意力工作区和专家工作区，按原内存公式求层内需求，再取每段最大值 W。对于图签名 g 和阶段 s，保留量为该签名历次 align(W+graph_extra_bytes) 的最大值。private 对各签名求和，shared 取最大值。未捕获的提交在已有池之上加临时区，捕获时不重复叠加。KV、状态和权重始终驻留。逐阶段峰值参加 fits 与 search 的容量筛选。

`execution.submissions` 含 workspace_by_stage、pool_by_stage，`execution.cuda_totals.pool_bytes_by_stage` 为最终预留。使用 exact_decode=True 可以检查全部 Decode 形状。仓库示例 `python examples/planner/planner_joint.py` 使用合成两层模型和 B200 参数，在 CP2、PP2、EP2、NVFP4 与 Split-KV 下，两段私有池分别为 79,616 和 241,408 字节。数值是该配置的理论结果。

### 如何核对池大小

在 Qwen3.8-27B、B200、CP2、PP2、handoff、NVFP4、输入 128、输出 4、分块 64、exact_decode=True 下，先用 `architecture={}` 导出 layers，再将其作为自定义层传回。两条路径的 TTFT 约 4.7972 ms，TPOT 约 1.9180 ms，权重及 KV 相同。原生阶段估算把阶段内最大注意力工作区加到阶段临时区，逐层路径按每层同时存活的部分计费，再取最大值。因此 GDN 和 Gated GQA 混合时，两条路径的私有池可以不同。逐层路径假定阶段内串行层能复用临时区。

检查私有池时，对每个签名先取该阶段对齐后的最大需求，再累加不同签名。重复回放相同大小不会增长。测试 test_custom_graph_joint 还验证了容量等于峰值时保留方案、比峰值少 1 字节时拒绝。测试 test_qwen_layer_pool 按捕获记录复核本例中无后续扩容的池。

## v1.20.12 不排空流水的在线预测与 CP 选择

在 requests 下设置 `experiment={"pipeline":{"microbatch_size":1,"streaming":True}}`，可同时使用 `serving={"estimator":"online","initial_output":2}`、`cp_algorithm="auto"` 和 `cp_chunk_sizes=[4,8]`。各 DP 副本仅使用已完成请求的长度，对仍长于已输出数量的样本取指定分位数。无样本时按先验长度逐段扩展。固定预测使用 fixed，oracle 保留已知长度对照。真实终点仅用于提交后的停止判断。每个候选按阶段可用时刻推进，比较 (末段完成−当前时刻)/本次输入行数，只有胜出方案提交 Graph 池变化。timeline 的 history_count、predicted_outputs 和 chunk_decision.trials 便于复核。

## v1.20.13 不排空流水的安全抢占与重计算

`preemption="recompute"` 时，在每个完成或到达事件后重算预测页数 ceil(min(窗口,输入+预测输出−1)/每页逻辑行数)。同一 rank 超额时从尚未提交下一步的请求中选择牺牲者，保留输出时间和历史最高位置，清空私有上下文，重入队后以常规分块算子恢复历史。`scheduling_policy="priority"` 允许高优先级请求在安全点替换较低优先级请求。在途微批直到末段完成都持有页面。timeline.preempted 区分 capacity 和 priority，recomputed_tokens 只统计已做过的行。默认按整段预测预留，v1.20.22 起可指定 kv_lookahead 按需扩展。

## v1.20.14 不排空流水中的跨 EP 与 DP 迁移

`serving={"estimator":"online","dp_migration":"cost_aware","migration":"balance","copy_overlap":0.5}` 分别要求 DP、EP 至少为 2，可与自动 CP、抢占和分块同时启用。以剩余预测行数 W 估算负载，移动 w 行的降幅为 min(w,W源−W目标−w)。balance 选择最大正降幅，cost_aware 再乘上源端最近一次每行服务时间并减去复制成本，要求收益超过 min_gain_ms。传输按各阶段有效 KV、状态、页表、链路及 HBM 计价。只迁移无在途计算的请求，源端保持所有权，目标预留页和槽位，复制完成才换卡。metrics.pipeline.copies 列出逐笔事件。copy_overlap 是允许首段继续发射的理论比例，已有后级计算继续运行。v1.20.20 起支持多 DMA，资源争用见 v1.20.21。

## v1.20.15 投机微批内逐请求接受、回滚与退出

`experiment={"pipeline":{"batches":[2,1]},"speculation":{"k":2,"seed":7,"request_paths":[{"acceptance":0},{"acceptance":1},{"accepted":[1,2,1]}]}}` 适用于本地 batch=3、输出 8。也可省略 pipeline，默认全批一组。按原始请求顺序分配独立随机流或确定性轨迹。每轮仅合并仍活跃请求的 Draft 和 Verify，相同形状复用静态计费，异形行走 Planner 的 packed 算子。每个 Verify 查询都计算 logits，序列本地注意力按各自历史计算。末段串行回滚总拒绝行数 × rollback_us。一次 Verify 可给不同请求提交不同数量的 token，完成即从下一轮退出。speculation.paths、pipeline.token_ms 和 token_slo 均按请求统计。各微批仍各自占用 PP 流水。示例三条路径分别执行 7、3、3 轮，第一组共用 7 次 Verify。

## v1.20.16 逐层架构接入 Continuous Batching

`predict(m, plan, requests=trace, experiment={"architecture":{"layers":layers},"pipeline":{"microbatch_size":1,"streaming":True}})`。可省略 pipeline 使用常规轮次。每次按实际 lane 形状生成各层 packed 算子，投影按总行数计价，注意力和递归按各自序列历史分组。每阶段分别汇总驻留权重、预留 KV 页、GDN 状态和临时区峰值，Graph 池沿用逐 rank 容量检查。metrics.architecture 记录层归属、参数量和存储。跨卡迁移按实际层组成累加本地 KV 行宽及递归状态。支持 CP、EP 和自动布局。

## v1.20.17 逐层 Prefill 与背景 Decode 联合计费

静态自定义层可设置 `prompt=32,output=5,prefill_chunk_size=8,decode_batch=3,decode_history=64,decode_steps=6`。前四轮中，按前景局部行数加背景行数合并投影与 FFN，注意力和 GDN 仍按序列历史单独执行。余下两轮与前景 Decode 继续合批，随后移除背景。每层 mixed_chunks 列出各 Prefill 块的局部行数、背景行数及历史。背景总输出为实际活动轮数 × decode_batch × DP × EP，KV 按最后活动位置预留，状态按同时存活的最大值计算，权重不因背景分支重复驻留。

## v1.20.18 异构逐层 KV 导入与流水 DMA

指定 `kv_source=Plan(tp=2),cached_tokens=8,block=4`，目标可采用另一组 TP、CP、PP。按每层源和目的阶段、KV head 或潜变量、有效窗口和位置余数构造传输。GDN 按两侧 TP 的最小公倍数分片状态，目标每个 CP 副本保留一份。所有层先汇总到 GPU 对，再按最忙发送和接收端估算读、链路、写和启动耗时。目的页表对同一阶段只计最长有效范围。静态模式只在首块导入前景 KV，背景 Decode 已驻留。连续模式按首次消费外部前缀的请求组导入，抢占丢弃后重建需要重新导入。streaming 模式导入与运行中迁移共享 DMA 引擎和流队列，导入位于首段计算之前，reshard.queue_ms 记录排队。

## v1.20.19 连续前景、常驻背景与外部 KV 同时执行

在自定义层 requests 调用中同时使用 `decode_batch=1, decode_history=4, decode_steps=3, kv_source=Plan(tp=2), cached_tokens=4`。各 DP 副本各 EP 源保留指定数量的常驻 Decode 序列，背景占用 token 预算及 KV 页，外部导入只计前景。上一背景 token 尚未离开末段时允许仅发射前景批次，并保留背景状态。decode_steps 是各副本背景提交上限，省略时跟随前景直到结束。metrics.background 独立列出生成量、各副本步数和合并吞吐，TTFT 和 TPOT 只统计前景。

在项目根目录运行 `python examples/serving/streaming_joint.py`。两层合成模型使用 CP2、PP2、DP2、每个 rank 14 页、在线预测、自动 CP、优先级抢占、跨副本迁移和私有图池。五个前景请求合计输出 19 个 token，背景输出 6 个。两次抢占导致重算 10 行，因此外部前缀共导入 7 次，合计 43,008 字节。运行中另有两次迁移，合计 13,312 字节。测试逐事件检查 DMA 区间互斥和页数上限。示例后半段单独演示逐请求投机。

## v1.20.20 多 DMA 引擎共享导入和迁移队列

不排空 PP 下通过 `cuda={"dma_engines":2,"copy_streams":2}` 和 `serving={"max_inflight":2,"dp_migration":"balance","copy_overlap":1}` 配置全局复制资源。max_inflight 限制已接纳未完成的迁移，外部导入与迁移共享引擎和流。每次选择最早可用的流和引擎，开始时间取提交、流释放与引擎释放三者最大值。复制结束前两端预留页，下一笔均衡决策按迁移后的预测负载评估。metrics.pipeline.dma 记录实际峰值、区间并集和队列等待，metrics.dp 仅统计跨副本迁移。

## v1.20.21 外部 KV、运行中迁移与 PP 计算共享带宽

在 streaming 模式设置 `serving={"contention":"full","max_inflight":2,"copy_overlap":1}`。none 不仲裁，hbm 仅仲裁 HBM，full 还包含逐方向链路与拓扑端口。迁移分阶段读、传输、写入，外部导入按源和目标 GPU 流量分摊，计算按各 EP rank 每个 PP 段的内核字节和独占时间折算平均带宽占比。使用先接纳先预留的策略。对资源 r，已有占比 u、新任务独占需求 d，推进速度取 min(1,minᵣ((1−uᵣ)/dᵣ))，在预约边界重新计算。仅提交选中的候选。导入完成后首段才启动，copy_overlap 控制迁移对新发射的门控，不免除带宽竞争。segments 给出分段占用，pipeline.compute_stall_ms 与 pipeline.dma.resource_wait_ms 分别统计阶段和 DMA 的累计等待，不能直接当成端到端增量。

## v1.20.22 未知输出长度的逐页预留与按需扩展

在 streaming 流水中使用 `serving={"estimator":"online","initial_output":128,"kv_lookahead":0}`。未指定 kv_lookahead 时保留完整预测预留。0 表示按需，正整数表示最多前瞻多少行。准入时按历史和下一行检查页，选定实际输入块后按 ceil(min(窗口,历史+查询行数)/逻辑页跨度) 扩展，各请求必要页先于可选前瞻。若可选页使硬件容量检查失败则尝试只用必要页。提交后固定到末段完成，再按实际提交量重算，结束释放。timeline.allocation 包含 minimum、reserved 和各请求 pins。预测仍参与负载均衡。实际必要容量不足时允许在安全点抢占，单请求必要页都不够则判不可行。

## v1.20.23 逐请求投机的多种子重复仿真

`experiment={"speculation":{"k":3,"acceptance":0.6,"seeds":[2,5,7,11,19]}}` 为每个请求单独抽样。也可用 request_paths 指定各自条件概率。seeds 要求互异整数，不能同时给 seed。对每个候选用同一组种子重跑完整路径。总体吞吐取总 token / 总秒数，TTFT 和 TPOT 分别取各次均值，Token SLO 每个种子都必须通过。extensions.monte_carlo.runs 逐次报告，stats 是种子间统计，ci95 按整条仿真有放回抽样 1000 次取均值或总体吞吐的百分位区间。单种子不估区间。trace_seed 指明最接近平均时长的代表轨迹，其事件和算子分解只对应该次。区间仅反映给定假设下的抽样波动。

## v1.20.24 逐请求投机与动态流水共用事件时钟

给 `predict` 或 `search` 的 requests 增加 `experiment={"speculation":{"k":3,"acceptance":0.7,"heads":2,"seed":7}}`。默认启用 streaming，微批上限为 plan.batch。单级 PP 也走相同的 Continuous Batching 事件循环。可用 request_paths 替换 acceptance，按原始输入顺序传列表，或按请求 ID 传字典。每项给出条件概率 acceptance（标量或 k 项），也可给逐次验证的 accepted 个数序列。只有选中的验证消耗独立随机流，普通 Decode 不消耗轨迹。

1. Prefill 结束发首个 token。末级 PP 以 heads 个并行 BF16 预测头分轮提出最多 k 个候选。设 H 为隐藏维，V 为本 TP 分片词表，R 为一次预测的总行数，A 为活跃头数。每个 EP rank 的耗时为 `max(2RHV/F, 2(AHV+R(H+V))/BW)` 秒，取最慢 rank 后加入 DMA 仲裁。常驻权重为每卡末级 `2 × heads × H × V` 字节。draft 事件不推迟已经发出的 token。
2. 请求等待自己的 draft 完成，和已就绪的 Prefill、Decode 重新合批。验证行数 Q 受上下文、预算和可用页限制，按带历史的因果块计算 Q 行注意力和 logits。候选不可行时尝试普通 Decode。动态投机默认按需申请 KV。oracle 可提前缩短尾轮，在线预测只在提交时裁剪真实输出。
3. 连续接受 a 个时，提交 C=min(1+a, 剩余输出)，仅推进 C 行历史。末级增加 `(Q-C) × rollback_us` 微秒，C 个 token 共用完成时间。页保留到事件完成。以 8 入 9 出、k=3 为例，全接受的验证历史依次为 8、12，全拒绝走 8 至 14 再普通解码一次。

动态路径采用线性预测头，不包含独立 Draft 模型、树形验证和采样通信。时间线中 emit 大于 1 表示需要投影的行数，实际输出看 speculation 中的 committed。

## v1.20.25 动态多种子联合仿真与搜索

在项目根目录运行 `python examples/serving/streaming_speculation.py`。核心配置如下，命令行也可以用 --experiment 传入同样的 JSON，用 --kv-lookahead 2 指定预留行数。

```python
experiment = {
    "pipeline": {"microbatch_size": 2, "streaming": True},
    "speculation": {"heads": 2, "k": 3, "acceptance": [0.8, 0.7, 0.6],
                    "seeds": [2, 5, 7, 11, 19]}
}
```

示例仅用两层合成模型演示事件顺序。DP2、PP2、外部前缀 4 行，4 个长请求各生成 15 个 token、4 个短请求各生成 1 个，再动态到达 1 个生成 7 个。每次重新初始化队列、KV、预测历史、随机流、DMA 和阶段时钟。5 次共输出 355 个 token，合并吞吐等于 355000 除以五次耗时毫秒之和。平均耗时约 0.004412 ms。代表种子 5 有 3 个在途微批、2 个同时忙碌的 DMA 引擎，迁移 6 次，共 25344 字节。此数字不能外推到生产模型。

- metrics.monte_carlo.runs 可逐种子查看峰值、草稿时间、丢弃行数、抢占、重算和 DMA。timeline、requests、背景及迁移明细来自最接近平均耗时的 trace_seed。顶层 elapsed_ms 为均值，peak_bytes 为最坏值。
- TTFT 汇总 45 个样本，TPOT 约束逐一检查 310 个相邻 token 间隔，包括同次提交的零间隔。joint_slo.failed_requests 逐项保留种子与 ID。search 的 target_ttft_ms、target_tpot_ms 和 token_slo 要求所有种子达标。只有首 token 时 TPOT 为空。
- 置信区间按完整种子重采样。五个种子只适合功能复查。评估尾部风险应增加种子，并独立改变到达轨迹。本接口只随机化接受路径，输入请求保持固定。

## v1.20.26 独立 Draft 与动态 PP

在 requests 的 speculation 中用 draft 替换 heads。draft 接受 Model 或对应参数字典，词表须匹配。例如 `{"k":3,"draft":Model(64,1,4,2,16,128,512,4096),"acceptance":0.7}` 适用于词表 512 的目标模型。每个末级 EP rank 在同一 TP 组驻留一个独立 BF16 模型，使用通用 Planner 的 packed 算子，按最慢 rank 推进每一步。目标模型的其他 PP 级可继续执行。

设目标已提交历史 H，Draft 可复用位置 D。第一步按 H+1−min(H,D) 行补齐历史并读取最新 token，其后每步读一行。首次不共享目标的外部 KV。迁移或抢占后按新位置重建。8 入、k=3 的第一次提议读取 9、1、1 行，全接受后下一步读 2 行，全拒绝后读 1 行。时间线 draft.passes.rows 可审计。按每个槽位两模型较短上下文上限为 Draft 保守预留 KV 和完整提示词工作区，连同权重计入末级常驻字节，见 draft_reserved_bytes。未模拟独立物理设备。

## v1.20.27 树形提议与动态验证

speculation 中增加 `tree=[2,4,4], k=3`，每项为该层总节点数。独立 Draft 首步从根取候选，随后依次处理 2、4 个父节点，线性预测头路径按候选行计投影。接受概率是每层存在可接受后继的条件概率，须由调用方提供。没有假定树宽自动提高接受率。

预算、上下文或 KV 页不足时按完整层收缩。深度 d 的验证行 Q=1+Σwᵢ。历史为 H 时，逻辑可见注意力对为 QH+1+Σ(i+1)wᵢ，i 从 1 开始。用展平因果块加树掩码的保守工作量计时，包含被掩蔽的同级位置，不假设稀疏跳算。每个候选都占临时 KV 与 logits，仅一条路径推进历史。H=8 时本例验证 11 行，可见 121 对，全接受提交 4 行、丢弃 7 行。预算降至 6 行时只验证根与第一层。

## v1.20.28 多 DMA 引擎动态最大最小公平仲裁

不排空 PP 可设置 `serving={"dma_policy":"fair","contention":"full","copy_overlap":1,"max_inflight":2}` 和 `cuda={"dma_engines":2,"copy_streams":2}`。命令行使用 --dma-policy fair。默认 fifo 保留原预约行为。fair 下，外部导入可以提前入队，等待中的请求不能消费 KV，其他请求可以发射。异步导入明细位于 metrics.pipeline.imports，迁移位于 copies。

对每个资源 r，从单位容量扣除已排定的 PP 和 Draft 计算需求，余量为 Cᵣ。复制阶段 i 的独占需求为 aᵢᵣ，归一化进度速度为 xᵢ。保持 0≤xᵢ≤1 和 Σ aᵢᵣxᵢ≤Cᵣ。所有未冻结速度从零同步增加，首次碰到瓶颈就冻结占用该资源的流，对剩余流继续分配。推进至下一次到达、计算边界或阶段结束，扣除 xᵢΔt 的剩余工作并重新求解。读、链路、写分别仲裁。例子中独占 4 ms 的传输在第 1 ms 遇到同端口 1 ms 的任务，两者共享至第 3 ms，前者随后独占到第 5 ms。

公平性针对活跃 DMA 的归一化进度。计算预约优先，排队依旧先到先服务，copy_overlap 对首级的阻塞按独占服务时间折算。hbm 模式仅争用显存带宽，full 同时争用链路。

## v1.20.29 请求到达与投机接受路径联合 Monte Carlo

运行 `python examples/serving/joint_monte_carlo.py`。在 experiment 内把 arrivals 与 speculation 并列传入 predict 或 search。例如：

```python
experiment = {
    "arrivals": {"process":"burst", "qps":3000000, "burst_size":4},
    "pipeline": {"streaming":True, "microbatch_size":2},
    "speculation": {"draft":draft, "tree":[2,4,4], "k":3,
                    "acceptance":[0.8,0.7,0.6], "seeds":[2,5,7,11,19]}
}
```

沿用 requests 的顺序、ID、长度和优先级，在每次仿真前生成新时间戳。第一个请求从 0 ms 开始。poisson 的间隔为指数分布，均值 1000/qps 毫秒。burst 是每 B 个请求同时到达，批间均值为 1000B/qps。regular 采用等间隔。bootstrap 对原始排序后相邻时间差有放回抽样，不传 qps。省略 arrivals 保留原始到达轨迹。不能与 closed_loop 同用。

到达流按种子隔离，接受流按种子和请求 ID 隔离。不同布局复用同一组到达，所有事件重新调度。runs 中的 arrival_ms、rounds、queue_ms 和 p99_latency_ms 分别给出时间戳、逐请求验证次数、平均排队和该次运行的尾延迟。ci95.p99_latency_ms 是各次 P99 均值的区间，合并样本的 P99 见 metrics.latency_ms.p99。

示例使用 12 个合成请求，每轮输出 84 个 token，五轮验证次数分别为 31、36、37、30、32，DMA 峰值均为 2。示例采用高到达率以便让微型模型产生竞争。仿真固定请求个数和长度，包含尾部排空时间，结果不代表稳态可持续 QPS。

## v1.20.30 独立 Draft GPU 池

动态 speculation 同时传入 draft 和 `draft_pool={"workers":2,"tp":1,"device":"h100","link_gbps":50,"latency_us":5}`。search 从总卡数扣除 workers × tp 再枚举目标布局。predict 的 Plan 只描述目标，metrics.speculation.total_cards 包含两池。各 worker 独占一条双向串行通道，link_gbps 在这里按十进制 GB/s 计。单次往返毫秒数为 2L/1000+(输入字节+返回字节)/(带宽×10⁶)。每个 token ID 为 4 字节，首次发送历史，后续发送增量，重建后重新发送。

按微批内已分配数量、空闲时间选 worker，后续请求保持亲和。各 worker 的排队、传输和独立模型算子按事件串联，返回前不能验证，其他 PP 微批可继续。timeline 中 draft.workers 列出传输和每轮生成。每个 worker 保守预留全部目标槽位的 Draft KV，容量按各自设备校验。目标峰值不包含远端常驻显存。

## v1.20.31 树形稀疏验证 Kernel

在动态 speculation 中指定 `verify_kernel="sparse"`。标准多头、GQA 和 Gated GQA 的验证查询按祖先链计算，普通 Prefill、Decode 继续使用原路径。设根层 w₀=1，共 Q 行，历史 H，窗口 W，局部头数 h、维度 D。可见对 P=Σwᵢmin(H+i+1,W)，祖先索引数 A=Σwᵢmin(i+1,W)。无限窗口取 W=∞。每层 QK 与 PV 共 4hDP FLOPs，额外索引读取 4(Q+1+A) 字节，A 次标量寻址。假定一个查询组只读一次共享 KV，投影、logits、暂存行和回滚保持原量。对应 timeline.work 的 tree_attention_flops、tree_attention_bytes 和 ops_ms.tree_attention。

H=8、宽度 [2,4,4]、h=8、D=16 时由 154 对降至 121 对，每层少 16896 FLOPs，同时多读 180 字节索引，带宽受限时未必加速。此为融合 CSR 祖先索引的理想 Kernel，不覆盖跨 CP 分片、MLA 或 GDN 状态稀疏化。默认 dense。

## v1.20.32 DMA 与计算共同参与动态公平仲裁

streaming 下设置 `serving={"dma_policy":"joint","contention":"full","copy_overlap":1,"max_inflight":2}`。与 fair 的区别在于 PP 各级和共置 Draft 的计算事件也参与最大最小分配。每个副本每级只有一个活动任务，前级真正结束后才进入下一级队列。验证回滚占用末级时间但不占用链路。远端 Draft 使用独立池资源。

阶段独占时长 T，某资源流量 B，峰值 R，对应归一化需求 min(1,B/(RT))。将所有计算及读、写、传输阶段的需求放入同一组约束，逐事件更新剩余服务量。4 ms 独占 HBM 的计算在第 1 ms 遇到 1 ms 的复制，两者速度同时降至 0.5，复制第 3 ms 完成，计算恢复全速并于第 5 ms 结束。pipeline.events.segments 中记录分段 speed 和 load。统计采用阶段平均需求，候选布局按独占时长试算，实际提交后动态推进。

## v1.20.33 随机请求数与输入输出长度联合抽样

在 experiment 下加入 `workload={"count":{"uniform":[6,12]},"prompt":{"minimum":8,"maximum":32,"alpha":1.5},"output":[1,4,8,12]}`。三个字段分别支持固定正整数、闭区间均匀分布、截断 Pareto 和经验列表。列表有放回等概率抽样，重复值提高概率。Pareto 沿用 traffic.Length 的逆分布采样。模板按输入顺序循环使用，新增 ID 带序号。随机数量时使用共享接受模型。输入必须大于缓存前缀且总长度满足上下文，非法样本不静默裁剪。

按种子、字段、序号隔离抽样，再按 arrivals 生成到达，提交整个事件循环。每轮在 runs.lengths 保存实际长度。总输出吞吐=1000Σ输出/Σ耗时毫秒，input_tps 和 qps 同理。TTFT 按请求汇总，TPOT 排除仅生成首 token 的请求。吞吐区间按整轮同时重采样输出和时间，其他区间对应各轮统计量的均值。未设置 workload 时保持原始请求。

## v1.20.34 树宽与逐层接受率关联

在动态 speculation 中启用 `width_model={"correlation":0.25}`，此时 acceptance 表示单个候选的成功概率。省略 width_model 时沿用原来的逐层概率。确定性 accepted 轨迹不经过概率变换。

设上一层总节点数 m，当前层宽度 w。假定后继均匀分配且当前路径的父节点等概率，令 b=⌊w/m⌋，r=w mod m。对有 n 个候选的父节点，概率 ρ 时所有候选共享同一伯努利结果，否则独立。于是 F(0)=0，n>0 时 F(n)=ρp+(1−ρ)[1−(1−p)ⁿ]。该层条件接受率 a=(1−r/m)F(b)+(r/m)F(b+1)。每轮期望提交量为 1+Σᵢ∏ⱼ₌₁ⁱaⱼ，上限按实际验证深度和剩余输出裁剪。见 paths 中 conditional 与 expected_commit。宽度 [2,4,4]、p=0.5、ρ=0 时为 [0.75,0.75,0.5]。这是覆盖概率假设，不能从模型参数推断真实命中率。

### 六卡联合示例

运行 `python examples/serving/pooled_tree.py`。四卡目标池（DP2、PP2）搭配两卡独立 Draft，启用 sparse、joint、外部 KV、动态预留、突发到达和随机长度。五个种子分别产生 11、8、8、10、8 个请求，共 570 个输入和 310 个输出 token，验证轮数分别为 20、11、25、21、16。采用微型模型验证计费和依赖，不作为硬件性能基准。

## v1.20.35 Draft 跨池竞争、弹性与动态 KV

draft_pool 设置 `workers=2,min_workers=1,startup_ms=2,idle_ms=10,shared_gbps=20,dynamic_kv=True`。搜索保留最大库存。每次派发检查空闲超时，由高编号起回收空闲 worker 及其历史。新请求遇到全部 worker 忙碌或已分配时启动下一台，启动时间计入排队。metrics.speculation.scaling 记录变更。

共享通道按半双工传输预约空闲区间，先预约的传输优先。时长为字节数除以 min(独立带宽,共享带宽)，两者按 GB/s 计。每个 worker 的 transfers 列出发送、返回和等待。动态 KV 按 ceil((历史+1+末层之前各层节点总数)/页长) 计每请求临时页。提交后收缩至有效前缀，退出、抢占或缩容时释放。可设 max_pages 作为每 worker 上限，超额布局不参与搜索。

## v1.20.36 树形验证与 CP、MLA、DSA 及 Tile

动态 sparse 验证可指定 `tree_tile=[2,4]`。算子计算每行有效键数 min(历史+深度+1,窗口,DSA TopK)，无窗口或 TopK 时忽略对应上限。标准 Ring 路径按 CP×PCP 交错划分查询，MLA 和窗口路径按 PCP 分查询、CP 均匀分键并向上取整。每个 Q Tile 按组内最长压紧键数向上取整至 K Tile，包含尾部填充。取发射对数最大的 rank，tree_tile_utilization=tree_pairs/tree_padded_pairs。每对每头 MLA 计 2×(nope+rope+value) FLOPs。沿用原布局的索引、访存、交换及归并估算，按紧凑列估计计算利用率，未模拟稀疏地址的逐事务映射。

H=8、宽度 [2,4,4]、CP2、DSA TopK=3 时每层最忙分片有效对 22、发射对 48，利用率 45.83%。原 v1.20.31 的 CP 和 MLA 限制在此路径解除。

## v1.20.37 逐 Kernel 动态公平仲裁

在 streaming 中使用 `serving={"dma_policy":"kernel","contention":"full","copy_overlap":1}`。Execution Engine 读取每个 EP rank 的实际算子顺序，合并各 rank 的 Kernel 起止边界。区间内每个 Kernel 对资源 r 的归一需求为 min(1,字节数/(独占秒数×峰值带宽))。控制器将同一级各 rank 作为同步组，与其他 PP 级和 DMA 共同进行最大最小分配，每次 Kernel 切换、DMA 切换或到达后重新计算。共置独立 Draft 同样细分。远端池有独立设备和通道。

timeline.pipeline.events 中 segments.kernels 按 rank/层/算子列出名称。各段长度乘 speed 求和应等于独占服务量，回滚另算。阶段平均策略 joint 继续保留。同步组假设不表示同级各 rank 可以自由漂移。

## v1.20.38 长度相关性、非平稳到达和跨请求相关性

workload 可指定 `length_correlation=0.7,lag_correlation=0.4`。Serving 分别生成两条独立的标准正态 AR(1) 序列 X、Y，递推 Xᵢ=λXᵢ₋₁+√(1−λ²)εᵢ。输入与输出的分位数为 Φ(X) 和 Φ(ρX+√(1−ρ²)Y)，分别套用均匀、截断 Pareto 或排序经验分布逆函数。ρ、λ 在 [−1,1]，是潜变量相关系数，离散化后的长度 Pearson 系数一般不同。未指定时保留旧随机流。

`arrivals={"schedule":[[0,1000],[1,0],[3,2000]]}` 从 0 ms 起按分段常数 QPS 生成非齐次泊松流，首请求仍固定在 0。其后抽取单位指数变量，跨区间逐段扣除 QPS × 毫秒/1000。例中抽到 2 时第二个请求在 3.5 ms 到达，允许中间零流量，末段须为正。

## v1.20.39 非均匀树、逐节点条件概率与动态选树

运行 `python examples/serving/adaptive_tree.py` 可联用此前四版能力。动态 speculation 用 `nodes=[[0,0.6],[0,0.4],[1,1],[2,1],[3,1]]` 替代 tree 和 acceptance。根编号 0，列表从 1 开始，每项是已存在的父节点和条件概率。兄弟互斥，概率和不能超过 1，剩余质量代表停止。该例允许 1→3→5 和 2→4 两条路径，未裁剪期望提交 1+1+1+0.6=3.6。node_path 给出采样结果。

启用 `tree_policy={"fixed_rows":30,"level_rows":1}` 后，模型逐请求枚举每个父节点保留概率最高的前 b 个子节点与各深度前缀，保证父节点存在并满足行预算。节点可达概率为沿途条件概率乘积。按 (1+Σ节点可达概率)/(固定行数/当前微批请求数+总行数×(1+历史/隐藏维)+深度×每层开销行数) 选择最大者。此为可解释的等效行数启发式，实际延迟再由 Planner 逐算子计算。timeline.tree_decisions 记录候选分数及所选节点，实际提交前仍可受 KV 和合批预算裁剪。

## v1.20.40 八模块架构与验证入口

[架构与源码映射](architecture.md) 列出了八个包、主要调用关系和兼容路径。动态流水可用 `from ifsim.validation import audit` 后调用 `audit(result)`，对于多种子结果检查代表轨迹。使用 `sensitivity(predict, model, plan, options, "block", [1,2,4])` 可固定随机配置进行单因素扫描。
