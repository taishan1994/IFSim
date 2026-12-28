# 访存与内核选择

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

## v2.10.0 把访存事务和缓存状态跨轮传递

在 `integrated.transactions` 中显式选择跨轮 L2。默认 `state="phase"` 保持既有分阶段策略。`cold` 从空缓存出发，`steady` 先按第一次负载预热一遍，`snapshot` 从 `initial` 读取显式条目。容量单位为 B，速率单位为 GB/s。跨轮模式按位置逐步计算 Decode。

```python
import ifsim as s

model = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
device = s.DEVICES["b200"]
cfg = dict(state="cold", l2_bytes=4*2**20, l2_gbs=15000, namespace="model-A")
x = s.predict(model, device=device, prompt=16, output=4, integrated={"transactions": cfg})
initial = x.execution["l2_snapshot"]
y = s.predict(model, device=device, prompt=16, output=4,
              integrated={"transactions": dict(cfg, state="snapshot", initial=initial)})
```

每个 DP、EP、PP 坐标拥有独立的对象 LRU，相同 TP 分片用本地代表卡计价。权重按命名空间、层、核、局部形状及格式识别。换模型时使用新 `namespace`。KV 与状态按请求标识和层识别，迁移到另一设备后不继承原设备的 L2。抢占后在原卡恢复可以复用未淘汰的历史。共享前缀的驻留与加载仍由 Prefix Cache 管理。这里仅保留实际读到的历史，打包的多请求历史按请求分摊，未解析的流量按私有访问处理。

试排基于已提交缓存的副本。只有被选中的卡、阶段和批次推进版本号，过期提交会报错。P/D Worker 分开维护，静态与连续批次可从 `execution` 获取末态。`write_back=True` 对识别出的中间写使用写回，其余沿用原口径。守恒式为 `HBM = read + write − hit − deferred + writeback`。未被逐出的脏对象留在末态，不能再给每一轮加一次排空开销。

## v2.10.1 把多级搬运和发射限制放入 Tile 选择

`integrated={"buffering":{"staged":True,"buffers":3,"queue_depth":2,"latency_us":0.1,"keep_steps":True},"trace":True}` 让合法 Tile 按分段时间比较。硬件感知模式使用 Tile 的 CTA 驻留与补齐计算量，理想模式可指定 `tile_k`。

第 i 块加载开始时刻是上一块的加载服务结束、同一缓冲的上次消费结束和异步队列空位可用时刻中的最大值。传输后再加固定延迟。转换、片上搬运、矩阵和向量阶段各自取上级结束和本级空闲时刻的较大值，再加本级服务。输出写回与预留的抢占时间在末端结算。`pipeline_timepoints` 逐块记录开始、就绪和上述四级结束时刻，单位 ms。

- `tail="actual"` 按实际 K 长度分摊尾块访存，硬件 MMA 仍按整块发射。`equal` 按块均分。`bank_conflict` 作用于片上搬运，`issue_gops` 给矩阵发射设置下限。`conversion_gops`、`vector_gops` 和 `sfu_gops` 可独立指定。缺少专用 SFU 参数时显示 `None`。
- 等长、无额外延迟、仅加载 L 和矩阵 C 时，单缓冲总计 `N(L+C)`。双缓冲及以上为 `L+C+(N−1)max(L,C)`。带转换、片上和向量的三块手算例见 `StagedPipeline.test_equal_and_ragged`，末次完成时刻为 15。默认简单模式继续使用闭式公式。

## v2.10.2 联合选择融合、重算、Tile 与 CTA

使用 `integrated={"fusion":{"joint":True,"recompute":True,"multi_consumer":True},"trace":True}`。显式 CTA 调度与融合同时开启时自动采用联合选择。每条候选边重新枚举 Tile，先加融合所需寄存器与 SMEM，再按分配粒度计算驻留和 Wave 数。三类边包括单次发射、相邻的前后处理融合、四个 BF16 GDN 投影共读一次输入。`multi_consumer` 控制最后一类。

设 `C[i,j]` 为合并第 i 至第 j 次发射后的局部服务价格，含事务、缓冲与显式预留。前缀最短时间为 `D[j]=min(D[i−1]+C[i,j]+launch)`。CUDA Graph 回放按图提交，不给每个候选重复加普通 CUDA 发射费。选定边的实际核、Tile、来源、占用和发射形状供图捕获及后续事件调度使用。对局部候选进行精确动态规划，跨轮缓存命中与其它流的竞争在选定后重新计价，不声称求解任意融合图的全局最优。

- 前处理重算次数为 `ceil(N/tile_n)`，需要扣除额外输入回读。没有净流量收益或资源不够时保留未融合路径。可查看 `recompute_flops`、`saved_bytes`、`fusion_rejected`。
- 16 行、隐藏维 5120 的 GDN 四投影合并可少读 `3×16×5120×2=491520` B。各结果是联合输出上的视图。测试同时核对 CTA 与融合四种开关组合、三发射小图穷举和寄存器不足时的回退。
