# 端到端精细计价

使用 `import ifsim as s`。本页所有时间都是给定工作负载、硬件峰值和调度策略下的理论值。新开关 `integrated=True` 使用自动策略。未开启时保持历史路径，原有 `theory` 参数仍可单独生成对照报告。

[单卡 B200 并发搜索交互图](b200-slo.md)可以调整两项时延上限，查看每个候选的理论吞吐、显存和淘汰原因。[端到端验收](acceptance.md)可以切换默认与算子分段计价、切换理想与硬件感知模式、对比平均 TPOT 和最大 ITL，也可以核对八条执行路径的结果。

## 快速使用

```python
import ifsim as s

m = s.Model.from_hf("examples/models/qwen3.8-27b")
cfg = dict(device=s.DEVICES["b200"], prompt=8192, output=1024,
           kv_dtype="bf16", prefill_chunk_size=8192, max_num_batched_tokens=16384)

# 单请求。逐一计算 1023 个 Decode 间隔
a = s.analyze(m, **cfg, exact_decode=True, integrated=True,
              theory={"verification":{"strict":True}})
print(a["pricing"]["phases"]["prefill"])
print(a["pricing"]["phases"]["decode"])

# 闭环。对每一档并发 C 提交 10C 个请求，检查各请求的时延
log = []
winners = s.search(m, 1, **cfg, batches=[1,2], integrated=True,
                   max_ttft_ms=2000, max_tpot_ms=30,
                   certify={"plans":[{}], "multiple":10, "keep":1, "log":log})
for item in log:
    print(item["plan"]["batch"], item["status"], item["reasons"])
if winners:
    print(winners[0].metrics["certificate"]["worst"])
```

| 需要回答的问题 | 建议入口 | 读数位置 |
|---|---|---|
| 哪些算子改变了价格 | `predict(..., integrated={"trace":True})`，先用短输出 | 静态 execution.integrated_trace 中的 kernels、origin |
| 哪些因素改变了 TTFT 或 TPOT | `analyze(..., integrated=True)` | pricing.phases 中基础耗时与各项增量 |
| 提交时序和 KV 页是否可行 | `predict(..., requests=trace, integrated=True)` | timeline 各轮和 requests 各请求 |
| 哪些方案能通过限制 | `search(..., certify=...)` | log 中所有候选，certificate 中最坏场景 |
| 对照某条公式或检查守恒 | `theory={"verification":{"strict":True}}` | extensions.theory 或 metrics.theory |

`integrated=True` 会从本次真实的算子形状和部署参数推导价格，无需手工填写算子表。默认启用融合、事务对齐、Tile 搬运、分支并行、物理通信、显存对齐和常规开放流量的弹性事件回放。L2 容量、主机与外网处理时长、热点前缀、压力比例和功率需要显式假设。保留原有的设备和 `performance_model`，可选 `hardware_aware` 使用给定硬件 Tile 参数。

计算顺序为请求与布局 → 层与算子 → 内核时间与显存 → 事件调度 → 首 Token 与逐 Token 时刻 → SLO 与搜索排序。单次选择只结算一遍。单独传入 `theory` 可以继续做独立分析；不把相同算子在独立报告中计算的时间再加到主结果。

## v2.8.1 编译阶段统一计价

在 `predict`、`analyze`、`search` 使用同一个 `integrated` 参数。命令行使用 `--integrated` 或 `--integrated-config config.json`。设为 False 或不传关闭，True 等价于自动配置，`{'auto':False}` 只启用显式设置。每次调用独立，嵌套 Worker 继承同一策略。

```python
m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
x = s.predict(m, prompt=16, output=4, exact_decode=True,
              integrated={"auto":False, "kernel_us":0.1, "trace":True})
print(x.execution["integrated_trace"][0]["summary"])
print(x.ttft_ms, x.tpot_ms, x.output_tps)
```

每个 Prefill 分块、混合轮和 Decode 位置先按实际层次、分片、精度和局部行数编译一次，核对时间之和，然后替换对应算子的价格。每个本地内核可额外指定设备侧固定启动微秒数 kernel_us，默认 0，与 CUDA 主机提交分开。未融合时每相增量等于本地内核数乘 kernel_us 除千。结果写入 `prefill_work` 和 `decode_work` 的 integrated_ 字段，动态回放查每轮 work。trace 开关保留逐核明细。未开启精确 Decode 时遵循原有按区间中点采样。所有候选先计价后检查约束，显式附加的 theory 报告不重复计费。

## v2.8.2 自动识别张量与融合候选

自动策略的 fusion 根据行数、局部列数和 TensorSpec 推导中间张量，例如 gate_up 的 [M, 2I] 在 BF16 下占 4MI 字节，融合激活节约 8MI 字节。Gated GQA 只消除 Q、K 临时量，Z 和 V 保留。也识别 SiLU 与乘法、路由投影与 TopK。每一阶段在合法相邻边上用动态规划选择代价最小的互斥融合对，合并内核归入矩阵名称，origin 保留原名称。通信、跨层和显式 CTA 调度边界不跨越。

`integrated={'fusion':{'registers':128,'smem':65536,'recompute':True,'convert':True},'trace':True}` 可另开激活重算与独立量化转换融合。按输出列 Tile 数估计重算次数，节约非正时放弃。寄存器按每线程计，SMEM 按 CTA 计，额外默认 8 寄存器和 0 字节，未指定硬件 Tile 时按 32 寄存器检查。默认保留显式独立转换。融合后使用计算和片上服务量的保守串行和，HBM 扣减读写，再取瓶颈。显存预留仍可保守包含原始转换临时区。

## v2.8.3 事务对齐与有界缓存复用

例如 `integrated={'transactions':{'sector':32,'offset':2,'row_padding':4,'l2_bytes':1048576,'l2_gbs':8000,'warm_weights':True}}`。矩阵输入、权重（含比例因子）与输出分开取整。连续区间按首地址偏移与总跨度向上取整，非零行间距按每行起点对事务大小的模周期求和。其他内核采用单区间上界假设，不能还原未知地址分布。

自动设置 sector 为 32 字节，偏移与行间距为零，未给容量时不假定跨核命中。提供容量时采用全相联、写穿的对象 LRU，按阶段隔离。只有已知消费者的直接中间量可复用，权重仅在 warm_weights 开启时以稳态相同 Decode 的前一轮预热，关闭时各轮冷起。重放不把未采纳的调度候选当作已执行访问。有效 HBM 字节等于 transaction_bytes 减 l2_hit_bytes；若给定 L2 速率或硬件 profile，命中仍占片上服务时间。默认硬件 Tile 内重复访问由原 scenario 处理，不再次扣减。

## v2.8.4 把 Tile 搬运、填充和排空接入 GEMM

自动读取硬件感知模式选中的 K Tile、缓冲级数、驻留和共享内存。理想模式采用 K=32、双缓冲、M/N 各至多 64 的分析假设。`integrated={'buffering':{'buffers':2,'latency_us':0.02,'issue_gops':100000,'bank_conflict':2}}` 可改写。硬件模式请用 execution_profile 选 K，避免 Tile 与驻留不一致。

设 B=ceil(K/tile_k)。将矩阵读取服务和算力工作各分成 B 个等量段，掩码尾部已包含在原始工作量或硬件填充中。单缓冲取 B(L+C)，多缓冲取 L+C+(B−1)max(L,C)，再加一次输出写回与已有 CTA 延迟。L 为单段读时加搬运延迟，C 为算力、片上访存、指令发射各自耗时最大值除 B。可选 loader_fraction 将吞吐按角色拆分，bank_conflict 作用于有共享内存估算的硬件 profile。此式替代原矩阵时长，不叠加旧 Roofline 时间。超过共享内存预算的布局会被拒绝。

## v2.8.5 从逐层依赖自动生成并发事件

从已有算子序列识别 GDN 的 QKV、Z、A、B 投影，以及 MLA 的低秩投影与 DSA 索引投影。q_up 与 index_query 都等待 q_down。其他边界保持原有依赖。按流内顺序、依赖和剩余服务量推进到下一次完成，不手填并行收益。每个事件按独占服务量除以时长形成资源负载，满带宽的并发访存不会凭流数加速。

`integrated={'events':{'streams':4,'hbm_reserved':0.2,'compute_reserved':0},'trace':True}`。预约比例只描述外部任务，默认零。每个汇合区间耗时按 HBM 服务下界和剩余时间分摊回各算子，供逐层和 PP 汇总；这是一条等价串行账单。实际分支区间查看 fork_start_ms、fork_end_ms 和 fork_ms，均相对于本次分叉。切成 streams=1 可做串行对照。

## v2.8.6 集合通信与物理链路竞争

自动项 network 在编译时把每条同步通信还原成通信组，按 Topology 的 per_node 和 rank_order 分配物理端点。每轮在同一 Stage 同时启动所有组，节点内发送和接收各有独立设备链路，节点外路径依次占用 GPU 注入、节点上行、对端下行和对端 GPU 接收端口。以 GB/s 为单位，单流时间为字节数除以带宽再除以 $10^6$ 毫秒。共享端口使用事件式公平分配，轮间有屏障。每轮再加 startup_us / 1000。无拓扑时所有卡在同一个逻辑节点。

例如 `integrated={'network':{'algorithm':'auto','nic_reserved':0.25,'startup_us':1},'trace':True}` 给其他业务预留 25% 的机间速率。link_reserved 控制机内端口。默认零预留、零启动，store_forward 默认关闭，开启后逐跳传输。AllReduce 从旧的每卡线量 $V$ 反推输入大小 $Vn/[2(n-1)]$，可选 ring、tree、hierarchical，auto 按实际时间择优。AllGather、AllToAll 采用分轮 Ring，PP 对应相邻 Stage 点对点传输。CP Ring 重新计算每个块能隐藏的时间。Grouped MoE 按整数路由矩阵估计正反向交换，再按 chunks 和 overlap 计算可见部分，MoE 自带的 startup_us 与网络启动为两种可独立设零的开销。

`integrated_network_ms` 是当前相可见通信总和，`integrated_wire_bytes` 汇总单副本组中实际有向流的有效载荷。逐核结果包含所选算法、轮数及服务量最大的端口。该层假设 PP 各 Stage、不同 DP 副本之间没有额外同步的集合通信竞争，可用预留比例做敏感性分析。

## v2.8.7 物理显存与逐轮准入

自动项 arena 以每卡、每 PP Stage 为单位，六类逻辑驻留量 $x_i$ 各自向上对齐到 page 字节，默认 256。设基址 $B=\sum_i\lceil x_i/P\rceil P$。Graph 私有池已包含的激活不再叠加。可设置 capacity_bytes 作为单卡配额，上限为设备容量。未指定额外分配时只对齐六类总量，KV Token 分页仍按原 block 计算。

```python
blocks = [dict(bytes=100,start=0,end=1), dict(bytes=200,start=0,end=4),
          dict(bytes=150,start=2,end=3)]
r = s.predict(m, prompt=16, output=4,
              integrated={'arena':{'page':1,'allocations':blocks}})
print(r.execution['integrated_memory'])
```

每个块的 start、end、delay_ms（默认 0）单位为毫秒，表示相对于一次局部工作区生命周期的时间。stage 可指定零基阶段，默认每阶段都应用。共享 storage 名称时引用计数，释放发生在最后一个引用结束并经过延迟后。先释放后分配，首个适配空洞满足块的 page 对齐，地址不会搬迁。上述例子中同时存活最多 350 字节，150 字节放不下第一个空洞，因此需要额外 450 字节连续地址空间。峰值按 $B$ 加 extra_extent_bytes 检查，差额计入 Memory.reserve。静态超限令 fits 为 False，动态候选不准入或重排，无可行轮时沿用 Incompatible。动态 trace 查看每轮 integrated_memory。这是单次工作区约束，跨轮长驻分配应计入 reserve 或图池。

## v2.8.8 客户端排队与闭环反馈

没有 CPU 与外网的理论参数时不做额外假设。开启 `integrated={'host':{'workers':2,'tokenize_us':1,'schedule_us':5,'output_workers':1,'sample_us':2,'detokenize_us':1,'bytes_per_token':4,'mbps':100,'inbound_ms':0.1,'outbound_ms':0.1}}` 后，静态和 Continuous Batching 都按客户端观察计算。两个方向各一条串行带宽队列，每个 Token 在线上需要 $8b/(1000R)$ 毫秒，R 以 Mbps 计。输入按到达顺序传输，再等最早空闲的 CPU，耗时为 $(L_{in}t_{tok}+t_{sched})/1000$ 毫秒。同步批等待最后一条就绪，动态批把各自 CPU 完成时间交给 GPU 调度。

每条输出流先等自己的上一条 CPU 任务完成，再和其他流竞争输出 CPU，每 Token 耗时 $(t_{sample}+t_{detok})/1000$ 毫秒，回传后记为客户端时刻 $e_{ij}$。这里的 CPU 任务是可与后续 GPU 工作重叠的输出处理。逐请求 TTFT 为 $e_{i1}-a_i$，TPOT 为 $(e_{iN}-e_{i1})/(N-1)$。静态整批每一位置取所有请求的最晚完成时刻，client 项记录相对于设备时延的增量。原始设备时刻可在静态 extensions.client.requests 或动态 requests 中的 device_token_ms 查看。动态结果按原请求到达时间重算分布、逐 Token SLO 和总吞吐，客户端排队计入端到端约束。

闭环按 plan.requests 初始化并发，按最后一个 Token 交付时刻释放名额，按最早完成的一组名额重新重放已提交请求。该方法保留混合批次和投机同一时刻发出多个 Token 的情况，代价随补位次数增加，metrics.client.passes 给出重放次数。调度器内部的分块决策仍看 GPU 时钟。

## v2.8.9 开放流量、弹性副本与投机流水

普通 traffic 与 integrated=True 联用时自动采用 elastic。可用 `integrated={'elastic':False}` 保留旧流量引擎。带 PD、Agent 或 prefix_cache 的原有专门场景继续使用各自调度器。本节的副本组是完整 Plan，固定组内可含多个 DP 与 EP。对每个种子先生成到达轨迹，再按同一种子生成逐请求接受路径。例子如下。

```python
traffic = dict(qps=100, arrivals="regular", duration_ms=100, warmup_ms=0,
               min_samples=1, min_replicas=1, max_replicas=2, seeds=[3, 7])
r = s.predict(m, s.Plan(pp=2), prompt=16, output=8, traffic=traffic,
              experiment={"speculation":{"k":2,"acceptance":0.7}},
              integrated={"elastic":{"microbatch_size":1,"timeout_ms":50}})
print(r.metrics["good_qps"], r.metrics["sustainable"])
```

每个到达先经过可选 host 输入队列，再检查租户令牌桶、队列上限、过载保护与排队截止。按 FCFS、优先级或加权虚拟完成标签选取，满足租户保留和并发上限后绑定就绪 DP。每隔 scale_interval_ms 把所需副本数设为活动与等待请求之和除以 target_slots 后上取整，限制在副本范围内。默认槽数为 plan.requests。冷启动后按同时读取的实例数平分 storage_gbs，并受 host_gbs 与最慢 GPU 写入限制。没有在途请求或迁移的空闲副本可缩容，重新启动清空图池和调度历史。

每个流水段按实际编译结果推进。可选 timeout_ms 由原始到达算起，超时在下一次输出或投机提交时取消，已发工作计费。最后一跳传输超时同样算失败。每个种子独立检查到达队列积压、前后半窗平均排队、成功率、丢弃率及租户约束。到达队列用原始到达分组，good_qps 只数观测窗内完成且 TTFT 与最大 Token 间隔达标的请求，output_tps 按客户端交付数，input_tps 按完成的实际 Prefill 行数。卡时覆盖预热、冷启动和排空，独立 Draft 池按配置上限保留库存。设置 traffic.trace=True 可查每次扩缩容和微批流水。

## v2.8.10 开放流量下的动态前缀、路由与显存竞争

对于普通开放 traffic，可指定 `integrated={'prefix':{'tokens':96,'common_tokens':32,'variants':2,'pages':12,'sharing':False,'routing':True}}`，并设 block=8。这里显式假设同一命名空间内有两个轮流到达的 96 Token 模板，前 32 个 Token 相同。默认 variants=1、common_tokens=0。默认按租户隔离。开启 sharing 后，只有相同且非空的 Tenant.prefix_group 才能跨租户复用。模板身份由输入设定，未推断实际文本相似性。可和 v2.8.9 的投机、PP、扩缩及 CPU 组合。

一页覆盖 $B=block\times CP\times DCP$ 个位置，每次最多匹配 $\lfloor\min(L_{prompt}-1,L_{template},L_{window})/B\rfloor$ 页，无窗口时略去该项。缓存树按公共路径和变体后缀查找最长连续前缀，优先选择命中最多且仍满足租户、槽位和 KV 约束的端点。routing=False 只关闭命中优先。命中页从准入固定到首次读取结束。完整 Prefill 结束后才发布新页，淘汰最久未使用的未固定叶子。缩容清除被回收副本的树。

每个 EP 端点另留 pages 个只读缓存页，运行请求仍有私有 KV。每阶段单页按本卡各层 KV 宽度与精度、页表及 GDN 状态快照计算。读入和写回各需要一次读、一次写，成本为 $2n_{page}S_{page}/BW_{HBM}$ 加启动开销，分别记作 prefix_read 和 prefix_fill，进入 PP、CUDA 和 SLO 计价。并发未命中按各自产生快照计费。读写属于 GPU 本地副本，暂不在端点间传输。max_cache_pages 同时限制页池和私有页。每种子的 prefix.hit_rate 按观测窗内已准入请求的命中 Token 除以可复用 Token，分母在容量截断前计算。

## v2.8.11 有限候选集逐场景复核

用 `s.search(..., certify=cfg)` 或命令行 `--certify grid.json` 复核一个有限集合。默认开启 integrated。plan 决定每组并行布局，batches 覆盖各布局的批量，不传时用 plan.batch。也可以省略 plans，默认 TP、PP 从卡数的正因子取，其他切分维度为 1，静态 DP 按剩余卡数向下取整，开放流量默认 DP=1。chunk_sizes 和 qps_values 形成额外的离散轴。不会用中点预估删掉候选。

```python
log = []
cfg = dict(plans=[{}, {"tp":2}],
           variants={"bf16":{}, "fp8":{"dtype":"fp8"}},
           cases={"busy":{"integrated":{"events":{"hbm_reserved":0.25}}}},
           hourly=3, log=log)
rows = s.search(m, 2, prompt=16, output=4, batches=[1,2],
                max_ttft_ms=2, max_tpot_ms=1, certify=cfg)
if rows:
    print(rows[0].extensions['certificate']['worst'])
print([(x["variant"],x["reasons"]) for x in log])
```

每个 variant 是可选部署，禁止单独改变输入长度和到达。每个 case 是所有候选必须经受的压力场景，另含 base。integrated 字段按层合并，明确传 auto 时重建策略。静态逐位置执行，设 multiple=10 改成每档并发的十倍闭环请求。静态与连续上限均看逐请求的 TTFT 和平均 TPOT 的最大值，可另设 token_slo。无分流的同步批内各请求相同。开放流量沿用 TrafficConfig 成功率、最大间隔及稳定性约束。可传独立 holdout_seeds。额外限制包括 max_peak_bytes、max_latency_p99_ms、max_ttft_p99_ms、max_tpot_p99_ms、min_hit_rate 和 max_cost_per_good。费用按固定 cards 库存和整个计费时长，单价 hourly 为每卡每小时。

按最坏场景排序。吞吐和有效 QPS 取最小，时延、费用、峰值显存取最大，objective 可为 throughput、goodput、latency、concurrency、sustainable_qps 或 cost。返回对象保留 base 数值，静态查 extensions.certificate，动态查 metrics.certificate。pareto=True 仅返回非支配解。全部拒绝时查原地追加的 log。exhaustive 只表示所列场景与候选均已判定，不证明未枚举布局、未来随机轨迹和物理设备的最优性。

## v2.8.12 逐位置复核的模板复用与隔离

逐位置搜索中，同一前向的相同层模板只计算一次，再按出现次数扩展总服务量。设 $G$ 为模板集合，$n_g$ 为每个模板的重数，则相时长 $T=\sum_{g\in G}n_gT_g$。仅在无需保留程序、没有物理通信、没有跨层 L2 状态和逐核 trace 的情况下启用。状态依赖或多卡路径仍按原顺序逐核定价。

普通连续回放对同一预测内重复的整轮形状使用有界缓存，键包括各请求的历史位置、查询行数、阶段、输出数和重算量，以及总 KV 页和暂停数。只复用价格副本，不复用请求标识、队列、时间或调度决定。CUDA、投机、热专家、自动 CP、逐层自定义或显式轨迹等路径不走此缓存。`integrated={'trace':True}` 可在小规模样本上作独立对照。

Qwen3.8-27B，单卡 B200，BF16，输入 8192，输出 1024，分块 8192，总预算 16384。对 1023 个间隔全部复核，并与并发 1、10 个闭环请求比对。两条路径的理论 TTFT 均为 201.3471 ms，TPOT 6.7731 ms，输出 143.6130 Token/s。这是给定长度和精度下的算例，中点采样与逐位置均值相同不保证其他算例也相同。

## v2.8.13 同轨迹配对比较与区间约束

在开放流量的 certify 内加入 `uncertainty={'reference':'bf16','confidence':0.95,'draws':1000,'seed':0,'lower':{'good_qps':90},'upper':{'ttft_ms':2000}}`。reference 是 variants 中的参考名，省略时选择首个方案。可行方案仍按最差样本排序，区间只作为附加可行性约束。对每种布局、并发、QPS、分块及压力场景，按 TrafficConfig.seeds 对齐参考候选，训练组与 holdout_seeds 分开计算，两组都参与约束。若需真正独立的事后评测，可另传新种子只重放选定的一个布局。

每次从 $n$ 个完整种子中有放回抽取 $n$ 次，取种子级指标均值。将 draws 个均值排序，按最近秩读取双侧百分位点。配对差值先对相同种子的指标作候选减参考，再重采样。因此同一请求内的 Token、同一排队轨迹中的请求不会被当成相互独立样本。少于两个种子报告 insufficient_seeds，无法验证的区间约束不能通过。seed 在此只控制重采样。区间描述给定理论分布下的仿真变异，不覆盖硬件假设误差，也不包含多重比较校正。常量输入可能产生零宽区间。

从 certificate.uncertainty.cases.base.train 或 holdout 取 estimate 和 delta。good_qps、output_tps 可设下界，ttft_ms、tpot_ms、latency_p99_ms、cost_per_good 可设上界。时间分别对应种子内最慢首字、最慢请求平均 TPOT 和请求延迟 P99。原始最大 Token 间隔 SLO 仍单独检查。

## v2.8.14 视觉、LoRA 与辅助模型的逐核计价

静态 `experiment.multimodal` 叠加 integrated 后，视觉编码器按 Patch 投影、每层 QKV、双向注意力、输出投影、四倍宽度 FFN 的升维与降维、视觉到文本投影逐项定价。对于每张图 $P$ 个 Patch 和隐藏维 $D$，无因果掩码的 QK 与 AV 共 $4P^2D$ FLOP，按流式读 Q、K、V 并写结果计 $8PD$ 字节，保留原模型不另计归一化与激活的假设。视觉行数只在文字模型前插入一次。LoRA 每份副本都计算 $[T,K][K,r]$ 和 $[T,r][r,N]$，按适配器实际处理的请求数分别计算 Prefill 和 Decode。计价结果查 extensions.multimodal 的 vision 和 adapters。

额外库存、辅助 Draft 权重与 KV、视觉和适配器临时区按指定 Stage 合并。先扣除原对齐和地址上界增量，再对新库存完整重算，避免重复收取原有空洞。原有静态多模态限定 EP=1 与本地上下文。辅助 Draft 随每个目标步串行执行，逐位置模式使用其对应位置的间隔，不假定接受率。独立 PD 工作进程的 CUDA Graph 池也遵守同一容量配额。

## v2.8.15 逐位置投机验证与多预测头分组矩阵

同一轮同时提交 $H$ 个预测头时，第 $i$ 个头有 $r_i$ 行。令 $R=\sum r_i$，局部词表 $V_t=\lceil V/TP\rceil$，隐藏维 $D$。以 BF16 计，运算量 $2RDV_t$，访存 $2[HDV_t+R(D+V_t)]$ 字节，只有活跃头读取权重。逐个头的 $r_i$ 还用于硬件 Tile 填充与 Wave 计价。每个树层的节点宽度由实际参与该头的请求累加，未到达相应深度的请求不贡献行数。动态流水在 draft.passes 的 projections 中记录各 EP 端点。固定独立 Draft 与目标设备相同时继承硬件配置。

`experiment={'speculation':{'k':2,'tree':[2,1],'heads':2,'acceptance':0.7}}` 结合 integrated 和 exact_decode=True 后，对已提交 $i$ 个额外输出的每个可达状态，携带 $L_{in}+i$ 的历史长度重新执行验证。验证查询为树节点总数加 1，保留所有验证行的 logits。独立 Draft 使用对应位置的间隔。验收结果查看 extensions.speculation.verify 的 history 和 verify_ms。未开逐位置模式时沿用中点历史近似。此静态概率模型取期望提交时间，非均匀树拓扑和单请求随机路径可用动态流水。预测头权重只驻留最后一个 Stage，独立 Draft 对应 Stage 的 KV 和权重相加，串行工作区取最大。

## v2.8.16 跨池端口与计算通信联合仲裁

PDConfig.bandwidth_gbs 表示跨池总带宽。两侧各自使用 prefill_topology 和 topology 映射物理网口。每个 KV 分块的路由由实际层、KV 头与 CP 分片决定。若分块总字节为 $D$，经过资源 $e$ 的分片共 $d_e$ 字节，则该流速率 $x$ 消耗 $x d_e/D$。所有流在全局交换网络、单实例收发、GPU 网口、节点上行或下行及对应阶段 HBM 上同时满足容量，采用最大最小公平分配。启动按最大端点度数乘 PD 与 network 的启动时间之和。nic_reserved 对跨池网络和网口生效，hbm_reserved 对两个端点各生效一次。

当层级发送和 TP 归约重叠时，当前内核的端口需求按对应 Stage 的每卡平均远端字节除以独占时间估计。多个 Worker 共用出口时汇总需求。先留出算子保证份额，副本 DMA 使用剩余容量，未用完的 DMA 份额返还算子。PDConfig.dma_share 优先，其次沿用联合缓存拓扑设置，再取 network.dma_share（默认 0.5，None 关闭自动争用）。带宽份额是理论场景参数。每逢内核、分片或异步流结束重算速率。metrics.port_stall_ms 和 hbm_stall_ms 分列主导等待。trace 的 network 事件保留分段速率，乘时长求和应等于 payload_bytes。此模型按聚合分块做直通传输，不模拟交换机排队中的逐包丢失与重传。

## v2.8.17 PD、前缀复用与 Agent 客户端事件

对 `pd`、`prefix_cache`、`agent` 及弹性 PD 开放流量，配置 `integrated={'host':{'sample_us':1000,'outbound_ms':1}}`。入口、出口各用一条共享链路和独立的 CPU 池，排队时间按 FCFS 递推。相同请求一次只提交一个输出任务，其他请求可以穿插。末 Token 在 GPU 完成后即可回收 Decode 槽位及非持久 KV，闭环用户并发直到客户端收到该 Token 才能复用。输出处理异步执行，模型假定它不会阻塞下一步设备计算。

保留 `device_token_ms` 与 `device_end_ms`。令到达为 a、客户端收包时间为 c，TTFT = c₁ − a，TPOT = (cₙ − c₁)/(n − 1)，n=1 时无 TPOT。PD 的间隔约束使用最大相邻差，`transfer_tail_ms` 仍以设备首 Token 为起点。用户输出吞吐使用交付时间，开放 PD 只计位于观测窗内的交付，输入吞吐使用实际完成的 Prefill 工作量。Agent 子请求在所有父节点交付并等待各自工具耗时后汇合，再等待思考时间和自身入口排队。

## v2.8.18 端到端账单复核与请求守恒

联合使用 `integrated={'trace':True}` 和 `theory={'verification':{'strict':True}}`。在 extensions 或 metrics 下读 `theory.verification.checks`。内核时间之和应等于替换前时间加 delta_ms；并行分支按分摊的墙钟时间求和，独占时间保留在 isolated_ms。逐内核核对事务字节等于命中加实际 HBM 传输，远端链路流量另算。跨 DP 迁移带宽竞争使用包含检查点流量的有效 HBM 字节数。

显存核对逻辑峰值、对齐、活跃区间和空洞。PD 启用 `pd.trace` 时还核对各传输段速率对时间的积分。设备发出时间不能晚于客户端交付，取消请求只允许提交输出前缀。封闭请求按最早到达至末次交付重建吞吐，开放流量按种子和观测窗口逐一计数。没有保存相应明细时标记 skipped。strict 会拒绝无法解析的联合账单和不守恒的结果，跳过项没有获得验证。

## v2.8.19 跨池、前缀与任务级联合搜索

例如固定三卡，比较一个 P 加一个 D、两个 P 加一个 D。Plan 是 Decode 侧布局。传 `pd={}` 确定分池，variant 下的 pd 字典覆盖同名字段，基础配置中的其余字段保留。

```python
log = []
rows = s.search(m, 3, pd={"bandwidth_gbs":50}, batches=[1,2], prompt=16, output=4,
    max_ttft_ms=5, max_tpot_ms=2, integrated={"host":{"schedule_us":5}},
    certify={"plans":[{}], "multiple":3, "hourly":2, "log":log,
             "variants":{"one":{}, "two":{"pd":{"prefill_instances":2}}}})
```

固定库存按 P 和 D 的实例数分别乘 Plan 卡数，再求和。共享角色池按物理组数计一次。multiple 对合成 PD 请求使用显式 pd.concurrency 或本档 Decode 并发，单池缓存或 Agent 可传 requests 指定轨迹。PD 的 max_tpot_ms 约束最差相邻间隔，行内 tpot_ms 保留各请求平均值的最大值，max_gap_ms 单列。任务级 P99、有效 QPS 与单个有效任务成本均按完整依赖图统计，费用包含固定库存计费与工具费。多种子 Agent 逐种子检查节点约束、任务预算和工具失败。开放 PD 采用 traffic 的成功比例、稳定性和租户规则，按根任务到达时间划分样本。

## v2.8.20 区分 Split-KV 元数据与矩阵维度

内核明细同时返回 `matrix` 与 `shape`。矩阵只按原始算子声明识别，形状依次表示 M、K、N、常驻副本和活跃副本。CP 内的 `mla_decode` 可以带单元素形状 (splits,)，表示分片数。此时按实际读写量做事务取整，KV 归约单独计价，不再把分片数当成 K 维 Tile 数。

当 CTA 被挂起再恢复时，写出和恢复的流量已经在程序的 HBM 字节里。迁移调度器直接使用该数值，只有旧的逻辑字节口径需要额外加检查点流量。

## v2.8.21 异构精度候选隔离与搜索日志导出

在 search 时，已知计算格式缺少设备峰值会写入拒绝原因，例如默认 H100 的 NVFP4。无效参数、未知精度或错误配置仍然抛错。单次 predict 保留 ValueError 语义。CLI 可在 `--certify grid.json` 后增加 `--certificate-log results.json`，记录全部枚举方案，包括被 --limit 截去的方案。若无可行解，标准输出是空数组，退出码为 1，日志仍含各方案拒绝原因。

```json
{"plans":[{}],"variants":{"bf16":{},"nvfp4":{"quant":"nvfp4"}}}
```

在仓库根目录将以上内容保存为 grid.json，执行 `python -m ifsim search examples/models/qwen3.8-27b --cards 1 --device h100 --batches 1 --prompt 16 --output 2 --certify grid.json --certificate-log results.json`。

## v2.8.22 微批请求时钟与逐种子峰值

对于同步静态批，顶层 TPOT 表示末批屏障的平均间隔。PP 或异步出口下，每条请求都可能有不同的首 Token 时刻。certify 对每条请求计算 (末 Token − 首 Token)/(输出长度 − 1)，按真实微批人数加权，还原 DP 和 EP 的用户数。若设置 host 则直接取客户端时间。输出一个 Token 时不计算间隔，搜索把其 TPOT 约束贡献记为零。总吞吐仍为全部用户输出量除以最后交付时间。

例如 `Plan(pp=2,batch=3)`，`experiment={'pipeline':{'batches':[1,1,1],'prefill':[4,1],'decode':[1,0.5]}}`，输出 4。三个微批的首末时刻分别是 (5,19.5)、(9,20.5)、(13,21.5) ms。整批 TPOT 为 (21.5−13)/3 = 2.833 ms，最慢请求为 (19.5−5)/3 = 4.833 ms，故 max_tpot_ms=4 时拒绝。显式时长只用于手算；移除 prefill 和 decode 后，Planner 会从各阶段真实算子组成推导理论时间。

## v2.8.23 从分项变化还原 TTFT、TPOT 与实际计费时间

读取 `s.analyze(m, prompt=16, output=4, integrated=True)['pricing']['phases']`。对同步批，prefill 取所有分块之和，decode 取各位置的加权平均。用 base_ms 加 effects_ms 的全部带符号变化得到 compiled_ms，再加 additional_ms 的 CUDA 提交、KV 导入、PP、投机或客户端增量得到 total_ms。residual_ms 是实际总时间与该重建值的差。验证模式下 `integrated.attribution` 检查此式。

按融合、访存事务、Tile 搬运、设备固定开销、资源预留、可并行分支和通信依次计算差分。改变顺序可能改变单项归因，不能把各自单独开启的差分再次相加。base_ms 是该次编译替换内核价格之前的时间，已包含按当前策略确定的形状、路由或专家负载。要对比完整旧策略需重新运行 integrated=False。

动态运行中按观测到的 Prefill、混合轮、Decode 和种子归类，scope 为 recorded_rounds。各组是已记录轮次的累计服务时间，可能跨实例并发。实际总耗时和吞吐使用事件时钟；PD 和开放流量加 `trace=True` 到相应场景配置才能保留明细。

## v2.8.24 有界轨迹保留与确定性复核

长输出闭环建议设置 `certify={'plans':[{}], 'multiple':10, 'keep':1, 'log':log}`。所有候选的数值摘要、场景与拒绝原因始终进入 log。完整轨迹仅为排名前 keep 个可行方案以及正在评估的候选保留。筛选顺序与不传 keep 一致。若区间或 Pareto 筛选改变了入选范围，重新执行未留轨迹的入选方案并核对全部基础场景指标，差异会报错。certificate 的 candidates、accepted 是全网格计数，returned 是本次返回数量，replayed 标记是否额外重放。

Python 默认仍返回全部通过项。CLI 默认按 --limit 限制保留数，未指定时取 5。keep 只影响运行 IFSim 所需的内存和重放次数，模型的理论显存、服务量与搜索得分不受影响。

## v2.8.25 单请求、逐场景搜索与可复算示例

在仓库根目录执行 `python examples/planner/integrated.py` 运行不依赖显卡的小模型示例，打印七项耗时差分、守恒检查、达标方案和被拒方案。完整脚本见 [examples/planner/integrated.py](https://github.com/taishan1994/IFSim/blob/main/examples/planner/integrated.py)。

```bash
python examples/planner/integrated.py --b200 --quant bf16 fp8 int8 int4 nvfp4 --save single.json
python examples/planner/integrated.py --sweep --legacy --quant bf16 fp8 int8 int4 nvfp4 --batches 1 2 --save grid.json
```

第一条对每个量化预设执行原有和精细两种计价，输出 1 个请求的精确 1023 步平均。第二条完整运行 20 个闭环候选。单独看计价方式的影响时，应固定 quant 和并发，只比较同一方案的新旧数据。默认 KV 使用 BF16。INT4、INT8 为权重量化预设，FP8 和 NVFP4 使用相应低精度矩阵计算。默认理想 Roofline 与自动的 Tile 假设同时生效，全部是条件推算。

|预设|原 TTFT (ms)|精细 TTFT (ms)|原 TPOT (ms)|精细 TPOT (ms)|
|---|---:|---:|---:|---:|
|BF16|204.805|201.347|6.77426|6.77314|
|FP8|116.065|112.731|3.44781|3.44664|
|INT8|204.637|201.152|3.44781|3.44963|
|INT4|204.556|201.065|1.83496|1.83830|
|NVFP4|71.706|68.602|1.99094|1.98975|

BF16 的首 Token 示例按毫秒取整至三位小数，204.805 − 7.299（融合）+ 5.981（搬运与排空）− 2.140（并行分支）= 201.347。INT4、INT8 的 Decode 在该配置下服务时间略有增长。阶段变化方向取决于工作量和资源瓶颈。

## v2.8.26 流水与投机解码的 GPU 卡时守恒

将每个副本和 PP 阶段视为独立工作组，先合并组内重叠时间区间，再乘该阶段卡数。同卡提案只计最后阶段额外占用，独立 Draft 按每个 Worker 的提案计算区间乘其 TP 卡数，网络排队不计为 Draft 计算。没有逐阶段时间线时同步轮仍占用整个副本。busy_by_role 给出目标、同卡提案和独立提案的卡毫秒。

固定库存时，空闲卡毫秒等于库存卡数乘完整运行毫秒数，减去忙碌和加载卡毫秒。显式传入三种状态的功率（瓦）后，求和再除以 1000 得到焦耳，费用按总卡毫秒乘小时单价除以 3600000。这里是组级占用状态的功率假设。没有输入功率时不会报告能量。

## v2.8.27 B200 双约束交互图与跨设备回归

打开 [Qwen3.8-27B 在 B200 上的并发搜索](b200-slo.md)。页面同时显示 BF16 与 NVFP4，按 TTFT、TPOT 上限筛选已执行的闭环候选。表格保留临界点两侧数据，页面在构建时对照 CSV 核验吞吐与请求数。

- 执行 `python examples/planner/integrated.py --sweep --quant bf16 nvfp4 --through 32 --csv result.csv --save result.json` 可重新计算整张图。只复核两档时，用 `--batches 9 10` 替代 `--through 32`。
- 执行 `python -m unittest discover -s tests -p test_integrated.py` 检查集成路径。
- 执行 `python -m unittest discover -s tests -p validate_integrated_grid.py` 额外覆盖 H100、B200，五种量化、两种性能模式和多种模型及分片。对可行组合比较模板与逐核展开，对设备不支持的格式或无效 DCP 布局比较拒绝行为。

所有数值均为本地配置驱动的理论预测。所给上限限定了网格内的可行解；达到某一档并不保证其他长度、硬件配置或线上负载也能达到相同吞吐。

## v2.8.28 精细计价开关与同精度搜索对照

普通 `predict`、`analyze` 和 `search` 保留旧默认值。`search(..., certify=...)` 省略 `integrated` 时自动使用精细模型。此前的版本会把复核模式下顶层显式传入的 False 或 None 当作省略。现在显式关闭在静态和动态回放中都生效。CLI 使用 `--integrated-config policy.json`，文件内容为 JSON 布尔值 `false` 时关闭。空对象 `{}` 表示启用自动配置。

优先级由低到高为顶层、候选 variants、压力场景 cases。每条候选在自己的作用域计算，退出后还原先前设置。对同一批请求分别求两种策略的最优方案时可独立调用两次，避免将两个策略放在同一候选集中只返回一个第一名。

```python
import ifsim as s

tiny = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
for use_fine in (False, True):
    log = []
    rows = s.search(tiny, 1, prompt=16, output=4, batches=[1, 2],
                    integrated=use_fine, max_ttft_ms=1, max_tpot_ms=1,
                    certify={"plans":[{}], "multiple":2, "keep":1, "log":log})
    if rows:
        print(use_fine, rows[0].plan.batch, rows[0].metrics["certificate"]["worst"])
```

在[单卡 B200 同精度对照](b200-slo.md)中，NVFP4 并发 28 的最大 TTFT 从 2038.693 ms 变为 1950.975 ms，最慢请求的平均 TPOT 从 7.058 ms 变为 6.943 ms。首 Token 上限 2 秒时，准入结果随计价方式改变。逐候选开关在此前版本已生效，此修复不改变原有的 64 档自动计价结果。
