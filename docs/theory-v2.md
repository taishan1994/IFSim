# IFSim v2 理论建模与验证

以下示例使用 `import ifsim as s`。时间使用毫秒，容量使用字节。所有结果依赖输入假设，不包含实测校准。

## 快速上手

```python
import ifsim as s
m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
x = s.predict(m, s.Plan(tp=2), prompt=8, output=2, theory={
    "tensors": {},
    "collective": {"size": 4096, "choose": True},
    "mesh": {"flows": [{"id": "pd", "src": 0, "dst": 1, "bytes": 2048}]},
    "verification": {"strict": True},
})
t = x.extensions["theory"]
print(x.ttft_ms, t["mesh"]["ms"], t["verification"]["checks"])
```

### 如何解读结果

若要按真实模型的阶段和算子自动计算并影响性能与搜索结果，可同时开启 [integrated 端到端精细计价](integrated.md)。下述 `theory` 子报告保留独立对照口径。

- 默认 `predict` 和 `search` 保留原有时间口径。逐层配置、`pp_depths`、`experiment.multimodal` 参与主预测。使用 `capacity` 或 `refinement` 会改变候选筛选。
- `theory` 是同一候选上的可选分析，静态查 `extensions`，动态查 `metrics`。子图、网络与主预测可以覆盖同一工作，禁止把它们直接相加。报告不会自动替换主预测，也不自动改变排序。
- `tensors → fusion → events → arena` 依次描述张量、选择连续融合组、回放事件、追踪分配。另一条链路 `collective → mesh` 在逐轮流量上调度共享链路。不同报告的绝对时钟按各自输入定义。
- 可省略任意独立分析项。没有显式缓存轨迹时不猜测 L2 命中率。功率、流量、发射率、接受率和服务时间均为条件输入。
- `verification` 的 checked 仅代表对应恒等式成立。skipped 表示没有执行。检查通过无法证明硬件预测误差。跨版本对比请固定设备、模型、输入、随机种子和同一统计窗口。
- 一键复现用 `python examples/planner/theory_v2.py`。全部版本专项回归用 `python -m unittest discover -s tests -p test_theory_v2.py`。

### B200 闭环示例

在仓库根目录运行 `python examples/planner/theory_v2.py --b200`。单卡 B200，Qwen3.8-27B，输入 8192，输出 1024，KV BF16，理想 Roofline。每个并发 C 运行 10C 个请求。chunk 为 8192，每轮 token 预算 16384，TTFT ≤ 2000 ms，逐请求平均 TPOT ≤ 30 ms，零违约。下表为理论值，吞吐包含首 token 及 Prefill 时间。

|quant 预设|并发|最大 TTFT (ms)|最大逐请求平均 TPOT (ms)|输出 token/s|
|---|---:|---:|---:|---:|
|bf16|1|204.81|6.774|143.52|
|bf16|2|409.27|6.893|274.50|
|fp8|1|116.07|3.448|281.07|
|fp8|2|231.96|3.567|527.77|
|int8|1|204.64|3.448|274.40|
|int8|2|409.11|3.567|504.73|
|int4|1|204.56|1.835|491.90|
|int4|2|409.02|1.954|850.63|
|nvfp4|1|71.71|1.991|485.67|
|nvfp4|2|143.32|2.110|889.87|

INT8 和 INT4 使用默认低位权重、BF16 激活预设，FP8 和 NVFP4 使用低位激活。并发 2 时，INT4 的最大平均 TPOT 较低，但 NVFP4 的 Prefill 更短，因此 NVFP4 的全程输出吞吐更高。这里只扫描两档，不推定上限或开放系统稳定性。要扩大范围请修改示例的 `batches`，并检查 log 中的失败原因。

## v2.0.1 逐层参数与缓存统计

`analyze` 按编译后的每层几何在单逻辑副本上统计权重，分开列出本地各级驻留、存储和 KV。SwiGLU 每层增量为 3 × hidden × Δintermediate。GDN 状态不随位置线性增长。混合层不再套用单一投影拐点。用 `experiment={'architecture':{'layers':specs}}` 覆盖并查看 `layers`。

## v2.0.2 审计覆盖与指标分母

`token_slo={}` 返回 TTFT 的请求数、平均 TPOT 的多 token 请求数及 ITL 间隔数。开放流量按到达窗口统计请求达标率，按完成窗口统计 good_request_qps，时间为各种子窗口之和，不含预热和排空。无样本标记 skipped。`validation.audit` 保持异常语义，`validation.review` 返回 failed 或 unsupported。检查 `checks.segments` 后再解释 peak_fraction。

## v2.0.3 Planner 组合能力探测

`predict` 和 `search` 新增可选 `theory` 映射，分析结果写入静态 `extensions['theory']` 或动态 `metrics['theory']`，默认不改原预测和排序。`theory={'capabilities':{'cases':{'base':{},'tp':{'plan':s.Plan(tp=2)}}}}` 在当前模型和候选布局上实际运行各组独立参数，区分 supported、capacity 和 rejected，记录拒绝原因。每个 case 单独提供设备与负载。

## v2.1.0 张量布局与算子资源清单

`theory={'tensors':{'seq':32}}` 展开本地 Transformer 层的逻辑工作量，decode 的 seq 为含当前位置的长度。矩阵分列 payload、scales、zeros、活动副本与转换临时区；按未分配 CP 的输入长度列账，不替代分布式总耗时。可附 `specs={'a':{'shape':[3,4],'stride':[8,1]}}` 和 `kernels=[{'inputs':['a'],'outputs':['b','c']}]`，需定义全部张量。跨度按最大元素偏移加一，分配按 alignment 向上取整，同址别名不重复计费。

## v2.1.1 融合与重计算搜索

`theory` 同时传 `tensors` 和 `fusion={'max_group':3,'launch_us':1}`，按连续区间动态规划最小串行时间。每个 kernel 可指定 flops、scalar_ops、registers、smem、barrier。每组耗时为启动加算力、标量与带宽时间的最大值。中间值只有消费者都在组内且无别名或 retain 时才扣读写；额外消费者按 recompute_flops 计费。限于用户提供的合法融合链和 BF16 峰值，寄存器及共享内存按组相加。

## v2.2.0 访存事务与跨内核 L2 复用

`theory={'transactions':{'line':128,'l2_bytes':256,'accesses':[{'tensor':'kv','indices':[0,64,1],'width':2}]}}` 以元素下标生成地址，每 warp 合并同一行。按给定顺序进行全相联 LRU，写分配不读旧行，脏行逐出时写回；flush 可计入结尾写回。指定 hit_rate 时关闭容量推导。省略 accesses 时重放 tensors 的输入输出，适合小块精确分析，复杂度随触及元素数增长。

## v2.2.1 异步搬运与多缓冲流水

`theory={'buffering':{'tiles':8,'buffers':2,'load_bytes':4096,'flops':65536}}` 每块搬运等待上次搬运及同槽前块计算结束，计算等待数据就绪及前块计算结束。算力、issue_ops / issue_gops 和 smem_io × bank_conflict / smem_gbs 取最大时间。warps 可按 loader 和 compute 数量比例分配吞吐，省略时独享各自峰值。未传工作量时分别用 transactions 和 tensors 总量均分，适用于等长 Tile。

## v2.3.0 张量分支与非均匀 PP

`predict(..., pp_depths=[1,3])` 实际修改四层 PP2 的阶段归属和显存，静态与连续请求可用。`theory={'branches':{'inputs':['x'],'nodes':nodes}}` 另算给定子图。节点提供 id、inputs、outputs、stage、ms 或 flops 与 traffic，依张量名称推导残差、分叉、汇合。同阶段 weight 同名且 bytes 相等只驻留一次。跨阶段边若有传输耗时需显式插入传输节点。

## v2.3.1 视觉、LoRA 与 Draft 分阶段驻留

`experiment={'multimodal':{'vision':vision,'adapters':adapters,'draft':{'model':small,'stage':1}}}` 支持静态 PP。视觉权重和投影放在首级，合并后的图像 token 只插入一次。LoRA 默认随层分配，指定 stage 时集中放置。共享库存同阶段去重。可选同卡 Draft 每个目标步串行执行一次辅助前向，独立计 KV、共享临时区取最大；不含接受率收益，避免与投机计价重复配置。限定 EP1、本地注意力。

## v2.4.0 统一事件与关键路径回放

`theory={'events':{'phase':'prefill'}}` 默认使用 CUDA program 或静态分项，连续回放按轮内算子比例分配轮时长，流式 PP 保留阶段起止约束。已争用的时间只回放一次。也可指定 source 为 branches、fusion，或传 nodes 与 extra。节点用 id、ms、release、deps、stream、load 表示。逐资源最大最小公平分配，关键路径包含释放等待与争用，resource_bound_ms 为各资源累计服务需求最大值。反事实争用实验应传独占服务时间。

## v2.4.1 逐卡分配、异步释放与碎片定位

`theory={'arena':{'page':256,'allocations':[{'gpu':0,'storage':'kv','bytes':350,'start':0,'end':1,'delay_ms':0.2}]}}` 按页取整，首次适配、释放后合并空洞，不搬移。可用 events 事件名指定起止。相同卡相同 storage 共用引用计数，跨卡迁移两端各计一份。默认在静态阶段峰值上追加分配；重建完整时间线请用 include_base=False 并显式列出权重、Graph 池、KV 和临时区。OOM 报告首次失败及最大连续空洞。

## v2.5.0 集合通信逐轮展开

`theory={'collective':{'size':1048576,'ranks':8,'per_node':4,'choose':True}}` 默认 TP 组，size 为一份完整张量字节数，连续可分。Ring AllReduce 每卡发 2(P−1)S/P，ReduceScatter 或 AllGather 减半。All-to-All 逐轮轮换目的卡。Tree 使用全量二项树归约再广播，hierarchical 先节点内部再节点间。每轮取最慢边的启动加传输时间，choose 按无争用时间选最小者，物理竞争另算。

## v2.5.1 跨池链路与计算联合仲裁

`theory` 同时配置 collective 和 `mesh={'per_node':4,'nic_gbs':100,'flows':[{'id':'kv','kind':'pd','src':0,'dst':5,'bytes':4096}]}`，将通信轮次和附加流放在同一时间线上，不再加上 collective.ms。默认区分发、收端和节点上下行。可用 links 映射 GB/s，path 指定有序链路名，compute 传共享资源事件。默认直通同时占用路径，store_forward=True 逐跳完整转发。EP、CP、PP、Draft、卸载等流由调用方指定端点、字节数、依赖和启动时间。

## v2.6.0 逐层模型贯通开放流量与 PD

`experiment={'architecture':{'layers':specs}}` 可结合 traffic、pd、prefix_cache 和 agent 的现有合法配置。静态权重探查与每个 Worker 共用层描述，PD 重分片、前缀块容量及弹性迁移按层选择潜在 KV、普通 KV 或循环状态。两端须使用同一模型及 KV 精度，不假设不同格式可直接复用。测试覆盖多分支 Agent 与共享缓存。

## v2.6.1 开放到达与投机流水回放

`theory={'stream':{'traffic':cfg,'speculation':{'k':2,'acceptance':0.6},'cached_tokens':8,'timeout_ms':10}}` 使用 TrafficConfig 的到达和租户优先级，固定 GPU 池，按种子联动树路径、动态 PP、预热 KV 和按需重计算。replay_options 可设 max_cache_pages。超时在下一次输出或验证提交边界取消，已启动工作照计，释放活动请求及 Draft 页。good_qps 仅统计观测窗内未超时的完成请求。此回放不启用弹性扩缩或动态前缀淘汰。

## v2.6.2 CPU 排队与客户端延迟

`theory={'host':{'workers':2,'tokenize_us':1,'schedule_us':5,'sample_us':2,'detokenize_us':1,'bytes_per_token':4,'mbps':100}}` 按网络到达顺序排 CPU，连续请求用 CPU 完成时刻重新执行 Planner，静态同步批等待最后一条输入。采样和解码作为异步输出服务，不阻塞设备下一步。出口按 token 串行发包，叠加 outbound_ms，返回客户端 TTFT、ITL 和端到端分位数。静态使用平均间隔；仅适用同步批与显式连续请求。

## v2.7.0 解析剪枝与逐步复核

`search(m, 4, batches=[1,2], refinement={'variants':[{'dtype':'bf16'},{'dtype':'fp8'}],'top':4,'log':log})` 用卡数、分片约束、Embedding 加预留显存下界剪枝，静态中点计价排序，入围方案逐位置回放再做 SLO 筛选。可指定 plans 或并行轴。top 截断的候选标 pending，未截断时 exhaustive 仅针对指定静态离散集合。无可行解仍可从 log 查原因。支持 throughput、latency 和 concurrency 目标。

## v2.7.1 状态能耗、成本与容量联合搜索

`search(m,1,batches=[1,2],max_ttft_ms=2000,max_tpot_ms=30,capacity={'watts':{'idle':80,'loading':200,'busy':600},'hourly':3,'log':log})` 默认每档 10 倍并发请求，闭环按逐请求平均 TPOT 筛选。传 traffic 与 capacity.qps 列表改为开放到达，限制最大间隔，要求每种子满足稳定性与 risk 上限。holdout 可添加独立种子作可行性复核。能量按各状态卡毫秒乘功率除千，成本按卡小时；固定库存默认开启，含预热排空，未提供功率不报能耗。按最差种子每达标请求费用和能耗执行预算，objective 可选 capacity、goodput、energy、cost。仅对枚举布局和负载网格报告最优。

## v2.8.0 跨模块守恒、版本差异和交互分析

`theory={'interactions':{'axes':{'batch':[1,2],'output':[2,8]}},'verification':{'strict':True}}` 逐组合复算，返回全网格以及每对轴的首两级差分 f11 − f10 − f01 + f00，其余轴固定首级。verification 可传 baseline 指标字典计算新值减旧值。检查关键路径、依赖、瞬时容量、服务量积分、传输、权重、融合、回收、请求与吞吐分母。strict 遇到失败抛错；跳过项不代表通过。A 表示结构量，B 为硬件条件界，C 为给定策略仿真，D 为随机假设。完整运行见[示例](https://github.com/taishan1994/IFSim/blob/main/examples/planner/theory_v2.py)。
