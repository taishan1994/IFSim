# MoE 与专家路由

[多 EP 持续批处理与跨卡调度](ep-continuous.md)提供动态请求、热点变化、逐轮路由与 B200 调度对照。

[MoE 专家负载、Grouped GEMM 与 EP 流水线](moe-pipeline.md)说明专家权重、分发缓冲、最慢卡耗时及可隐藏通信的计算方法。

路由层满足零基层号 ≥ first_k_dense_replace，且层号可被 moe_layer_freq 整除。其他层使用稠密 FFN。

默认采用最大覆盖。使用 `--routing uniform` 可按[专家覆盖概率](scenarios.md)计算均匀期望。

## 单卡工作量

令 T 为本地 Token 数，E 为专家总数，K 为每 Token 激活专家数。每卡拥有 A=E/EP 个专家，每个专家的本地中间维为 I。假设跨 EP 均匀分发，每卡收到 R=TK 条路由。

1. Router 将 H 维输入投影至 E 个分数，计算量 2THE。再调用 [Top‑K](kernels/topk.md) 估算筛选流量。
2. 每次分发或回收的链路字节为 2RH × (EP−1)/EP。
3. 路由 [SwiGLU](swiglu.md) 共需 6RHI FLOPs。活跃权重流量为 3wHI × min(A,R)，常驻容量则为 3wHI × A。
4. 加权合并按读 K 份写一份计。共享专家另执行一次全 Token FFN，再把结果相加。

以 E=256、EP=8、K=8、T=1 为例，每卡驻留 32 个专家，理想均衡下收到 8 条路由，最多读取 8 份权重。实际重复命中会减少读取量，热点专家则会增加最慢卡耗时。

若有真实路由分布，可用 [Grouped GEMM](kernels/grouped_gemm.md) 单独估算每卡工作量。[分组 MoE 路径](moe-pipeline.md)可按整数路由负载估算非均匀分配、专家权重访问和通信重叠。默认路径仍采用上面的覆盖近似。

[查看 Python 实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/blocks.py)
