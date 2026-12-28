# 算子执行明细

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

## v2.11.0 拆开 GDN、Gated GQA 与向量归约

打开 `integrated={"operators":True,"trace":True}` 会采用详细层定义。每个适用内核包含 `operator` 和 `substeps`。可用 `solve_gops`、`sfu_gops`、`reduction_ns`、`barrier_ns` 分别声明求解速率、特殊函数速率、一级归约的时延与依赖屏障开销。缺少专用求解速率时使用标量峰值，缺少 SFU 速率时只报告次数。

GDN 每个本地 value head 的块长为 C，键和值宽度 K、V。一次完整块的工作如下。

| 阶段 | FLOPs | 资源 |
|---|---:|---|
| 块内乘法 | `4C²K + 2C²V` | Tensor |
| 两次三角求解 | `C(C−1)(K+V)` | 求解或标量 |
| 读取状态并投影 | `2CKV` | Tensor |
| 状态更新 | `4CKV` | Tensor |

有效工作将尾块 C 换为实际行数，实际发射按完整 C 计。乘以批量、头数与各自块数后得到请求工作。连续分块会重新补齐，并在非首段读入状态。逻辑状态始终为每请求每层 `4×heads×K×V` B。Decode 每步依次衰减、预测、更新和读出，工作分别为 `1、2、2、2` 倍 KV，另计 exp。阶段内相依时间相加，整核取其与 HBM、片上服务的最大值。

Norm 的平方归约和缩放分列。旋转部分每个 Q/K 行执行 `3×rotary_dim` 次算术操作。Softmax 使用实际因果对数和行数，Flash 路径沿用在线更新与分片已有的统计下限。归约深度按行宽的二进制树估计。配合 `operators.sfu_gops` 可直接观察首个 Decode 间隔的变化。

## v2.11.1 统一 Attention、稀疏验证和精度转换的访问

`integrated={"access":True,"trace":True}` 把已有 HBM 请求划分成独立的物理地址区间，交由 `transactions` 计算扇区，再进入流水线和资源仲裁。`accesses` 的 `logical` 是该区域原有字节，`issued` 是实际发出的请求量。与已有行对齐或稀疏随机访问惩罚取兼容的下限，避免为同一段再计一次流量。

- KV 以逻辑块号查 `access.page_map`（每项为物理页号），相邻的物理行可以合并。没有映射时假定连续。对每个区间 [a,b) 和行宽 W，扇区 S 的发行量是 `ceil(((aW+offset) mod S+(b−a)W)/S)×S`。例如 16 行、行宽 128 B、每页 4 行、S=1024 B，连续为 2048 B，交错存放为 4096 B。CP 按本地代表分片的已计费历史量计算。DSA 由位置策略给出区间，未给具体索引的 scattered 采用分散区间假设。
- 稀疏树分开记偏移和祖先索引，只有一条路径时回到因果注意力。Split-KV 的中间量只在局部写和归约读各出现一次，工作区只分配一份。
- 权重与激活按真实的打包组、scale 和 zero 拆分。独立反量化有展开写和 GEMM 读，融合后消除中间往返。可选 `accumulator_splits=s` 表示 K 维分段间显式溢写。默认 s=1，若 s>1，M×N 累加器占 `M×N×accumulator_bytes` B，额外读写为该值乘 `2(s−1)`，与 Attention 的 Split-KV 独立。

## v2.11.2 让真实路由决策驱动专家、权重和通信

通过 `integrated.routing` 声明每个 EP 源的有序专家偏好。先按源和 Token 顺序处理容量，再把结果切成 `moe.chunks` 个传输块。每个专家副本的行上限为 `ceil(capacity_factor × 总行数 × TopK / 专家数)`。同一专家有多个驻留 Rank 时取剩余容量充足、当前负载较低的一张卡，同负载优先本地。

```python
import ifsim as s

model = s.Model(128, 2, 8, 2, 16, 256, 512, 4096, experts=8, top=2, expert_dim=256)
device = s.DEVICES["b200"]
choices = [[list(range(8))], [list(range(8))]]
cfg = dict(routes=choices, replicas=[[0,1]], overflow="reroute",
           patterns=[dict(phase="decode", step=0, layer=0, routes=[[[2,3]], [[6,7]]])])
x = s.predict(model, s.Plan(ep=2), device=device, prompt=16, output=4,
              moe=dict(chunks=3), integrated=dict(routing=cfg, trace=True))
```

`patterns` 从上到下首次匹配，静态路径按阶段从 0 编号，连续路径用调度步号。默认循环使用每个源的偏好行，`repeat=False` 要求行数完全相符。`overflow="drop"` 只看前 TopK 项，`reroute` 可继续向后找。`extensions.routing` 或 `metrics.routing` 记录每层每块意向、实际分派、丢弃、改派、专家行、源到目的矩阵、权重字节、精度与慢 Rank。容量决策先于分块，丢弃使用 `assignments=accepted+dropped` 核验。跨轮 L2 以专家编号区分相同形状的权重。

单独使用既有 `experiment.experts`、已开启精细计价且未要求冷复制时，会转入同一条执行路径。兼容字段 `experts` 保留首个选定层的工作量口径。独立冷复制实验沿用原路径。两层 EP2 示例中，原始 128 次意向在丢弃模式接受 48 次，改派模式全部接受。可配合工作量门槛拒绝少算的方案。
