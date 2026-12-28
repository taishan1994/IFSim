# 统一执行与搜索

本页记录各版本的理论假设与使用边界。运行 `python -m unittest discover -s tests -p test_unified.py` 复算逐版算例。所有延迟用 ms，容量用 B。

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

显式时长的阶段 DAG 在每轮按 prefill、decode 或 mixed 分派，指定同一合法 PP stage。依赖、流顺序与共享负载决定关键路径，作为前置 Kernel 进入流水；引用已有 operator 的替换图继续由原执行器处理。

## v2.17.2 · 动态显式网络流

动态 network.flows 按阶段注入额外传输。arrival_ms 相对批次起点，依赖完成与到达取晚。单流耗时为字节 / (10⁶ × 最窄链路 GB/s)，同向链路按负载竞争，各跳独立累计字节。流 ID 必须唯一，跨轮并发由执行引擎另行处理。
