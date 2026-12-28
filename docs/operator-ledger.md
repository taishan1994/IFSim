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
