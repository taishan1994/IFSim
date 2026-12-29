# 硬件感知 Roofline、Tile 与 Wave

IFSim 1.8 可以在每轮调度中为线性层枚举 Tile，检查线程、寄存器和共享内存约束，再比较 Tensor Core、标量、特殊函数、HBM、L2 和共享内存的资源时间。仅需 Python 和模型配置。整个过程不加载权重，不调用 CUDA，也不需要实测数据库。

## 先选择估算口径

| performance_model | 使用的约束 | 适用问题 |
|---|---|---|
| `ideal`（默认） | 原有逻辑 FLOPs、HBM、量化转换和通信 | 相同口径下比较模型或精度 |
| `hardware_aware` | 增加 Tile、Wave、理论驻留、多级流量和可选 SFU | 在给定架构和内核假设下，哪些资源限制速度 |
| `scenario` | 在硬件感知模型上修改各级效率和 L2 重用率 | 观察假设变化是否影响调度和达标率 |

下表来自 `examples/models/qwen3.8-27b/roofline.py`。模型为 Qwen3.8-27B，B200 单卡 BF16。前三列性能数据使用 8192 输入、1024 输出、单请求；最后两列使用[三请求双约束轨迹](dual-slo.md)，TTFT 目标 19.5 ms，间隔目标 8 ms。

| 模式 | TTFT ms | TPOT ms | 输出 tok/s | 三请求最慢 TTFT ms | 双达标请求 |
|---|---:|---:|---:|---:|---:|
| ideal | 204.805 | 6.774 | 143.52 | 19.499 | 3/3 |
| hardware_aware | 261.463 | 7.099 | 136.10 | 49.151 | 1/3 |
| scenario | 264.566 | 7.891 | 122.82 | 55.608 | 0/3 |

第三行假设张量、标量、HBM 效率均为 90%，L2 吸收 95% 的重复输入读取。调度器对每个候选重新估时，因此不同模式可以产生不同的请求分组和时间线。示例数字只用于说明对模型假设的敏感性，不能当作 GPU 实测值。此前[并发搜索](search.md)使用默认的 ideal 模式。

## 参数来源与假设

| 参数 | B200 SXM | H100 SXM | 解释 |
|---|---:|---:|---|
| BF16 峰值 TFLOP/s | 2250 | 989 | 沿用 IFSim 的 AISim 系统配置 |
| HBM GB/s | 7700 | 3350 | 同上，十进制单位 |
| 示例启用 SM 数 | 148 | 132 | 可覆盖的卡级配置，未查询本机设备 |
| 每 SM 线程上限 | 2048 | 2048 | 64 个 Warp，每个 32 线程 |
| 每 SM 寄存器数 | 65536 | 65536 | 32 位寄存器，线程上限 255 个 |
| SM / CTA 共享内存上限 | 228 / 227 KiB | 228 / 227 KiB | 每 CTA 最多 1024 线程，每 SM 最多 32 CTA |
| **假设 L2 带宽 GB/s** | **24000** | **16000** | 全卡聚合情景值 |
| **假设 SMEM 带宽 GB/s** | **40000** | **30000** | 全卡聚合读写情景值 |

资源上限参考 NVIDIA [Blackwell 调优指南 CC 10.0](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) 与 [Hopper 调优指南 CC 9.0](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) 的 Occupancy 章节。算力和 HBM 口径见[系统配置](config.md)。**L2、SMEM 带宽、候选 Tile、流水级数、寄存器需求和对齐方式均为可替换的示例假设。** 每个结果的 `execution.profile` 和 `execution.scenario` 保存实际使用的参数。

两个 SXM 预设可自动匹配。其他设备或修改后的设备可通过 `execution_profile` 传入 ExecutionProfile 或字典，CLI 可指定 JSON。只需给出 sms、l2_gbs 和 smem_gbs 即可构造，但省略的架构限制沿用上表，请按目标架构调整。可复制仓库内的 `examples/models/qwen3.8-27b/b200-execution.json`。同一个 profile 的候选和对齐假设用于该次预测所有精度，比较不同指令族时应按具体内核改写。

## 1. 从 CTA 算到 Wave

以 [第 7 轮](round7.md) 的 Gate + Up 为例，M = 260、K = 5120、N = 34816。输入矩阵是 M × K，权重是 K × N。Tile 记作 (x, y, z)，顺序为 M、N、K，候选列表中的每一项代表一个线程块处理 x × y 个输出，以 z 为步长遍历 K。默认 Tile 要能分别被 16、8、16 整除。

令 t 为每 CTA 线程数，r 为每线程 32 位寄存器数，p 为流水级数，w 为计算操作数的字节宽度。每个 CTA 暂存 A 和 B 的当前流水块，使用共享内存

$$
S_{cta}=\lceil pz(x+y)w\rceil
$$

检查单线程和单 CTA 上限后，由每 SM 的 CTA、线程、寄存器和共享内存预算取最小值。

$$
R=\min\left(B_{max},\left\lfloor\frac{T_{sm}}{t}\right\rfloor,\left\lfloor\frac{R_{sm}}{rt}\right\rfloor,\left\lfloor\frac{S_{sm}}{S_{cta}}\right\rfloor\right)
$$

R 为每 SM 可同时驻留的 CTA 上限。R 为零、对齐错误或超出资源限制时丢弃候选。没有任何可行候选时固定方案报错，搜索跳过。理论占用率为 Rt / Tsm。该比例作为诊断值，不能直接等同算力利用率。

普通 GEMM 的 CTA 数、Wave 数与最后一波造成的整体填充率为

$$
B=\lceil M/x\rceil\lceil N/y\rceil,\qquad
W=\left\lceil\frac{B}{N_{sm}R}\right\rceil,\qquad
u_w=\frac{B}{WN_{sm}R}
$$

假定边界 Tile 也执行完整 MMA，各波耗时相同且满波可使用全卡峰值。执行量与张量时间为

$$
F_{pad}=2Bxy\lceil K/z\rceil z,\quad
u_t=\frac{2MKN}{F_{pad}},\quad
T_{tensor}=\frac{F_{pad}}{P\eta_{tensor}u_w}
$$

式中已含 Tile 补齐和 Wave 空槽，不能再次乘除 Tile 填充率、Wave 填充率或占用率。可选的[CTA 驻留调度](sm-residency.md)计入寄存器分配粒度。未模拟 Warp 发射、跨 SM 集群、Split-K 或持久化内核。驻留较多的内核可能因最后一波留空而被高估。

对多副权重的 grouped GEMM，取 G = ceil(active)，假设总行数 M 在各组间均分，CTA 数改为 G × ceil(M/(Gx)) × ceil(N/y)。权重流量沿用路由模型的 active 期望值。启用[分组 MoE](moe-pipeline.md)后按每个专家的实际整数行数分别向上取整，再合并计算 Wave。

## 2. 分开计算 HBM、L2 和共享内存

A、B、C 在本节分别表示原算子输入、权重和输出的字节数。普通 BF16 对应 2MK、2KN、2MN。每个 M Tile 重读权重，每个 N Tile 重读输入。设 m 和 n 为单组 M 与 N 方向的 Tile 数。

$$
D_{repeat}=(n-1)A+(m-1)B
$$

$$
D_{L2}=A+B+C+D_{repeat},\qquad
D_{HBM}=A+B+C+(1-\rho)D_{repeat}
$$

ρ 是重复输入读取中由 L2 吸收的比例，默认 1。ρ 为零时所有重复读取都回 HBM。首次读取和输出写回不参与该折扣。模型没有根据 L2 容量推断命中率。

共享内存按转换后的计算操作数计，一次写入和一次读出。忽略超出有效矩阵边界的搬运，Scale、零点与输出不通过此缓冲区。普通 GEMM 的公式为

$$
D_{SMEM}=2w(nMK+mKN)
$$

分组权重项乘 active。量化路径下，HBM 与 L2 的权重项使用打包载荷、Scale 和零点；分离式反量化后的矩阵改用展开字节。原生低精度的独立量化输入使用打包激活及其 Scale。融合量化沿用原始输入流量。独立转换算子继续单独计费。详见[精度模型](precision.md)。

## 3. 多级 Roofline 与选择结果

各带宽时间是该级流量除以全卡带宽及其效率。每个内核取下列资源耗时的最大值，再在可行 Tile 中取最小值。同一字节经过不同层级的时间按完全重叠假设处理。

$$
T^*=\min_{tile}\max(T_{tensor},T_{scalar},T_{SFU},T_{HBM},T_{L2},T_{SMEM})
$$

对非 GEMM 内核，保留原始 Work 的张量或标量运算分类和辅助转换计数，假设逻辑流量经过一次 L2，不凭空添加 SMEM 搬运。只有 Work 已明确记录的 exp、rsqrt、sigmoid、softplus、reciprocal 会在设置 `sfu_gops` 后按每个函数调用一个等价操作计算，默认不独立计时。默认 Attention 和 GDN 递归本体沿用各自的逻辑工作量公式。启用[分块 Attention](attention-backends.md)后，Attention 单独核算共享内存、重复加载、在线 Softmax 和 Decode 并行度。多卡通信沿用原拓扑模型。

下面是上述 Gate + Up 的单层计算。每次调用取最小估时，平局优先补齐量小、L2 流量小的设计。

| Tile M × N × K | 每 SM 驻留 | CTA 数 | Wave 数 | 瓶颈 | 单层 µs |
|---|---:|---:|---:|---|---:|
| 16 × 64 × 32 | 5 | 9248 | 13 | SMEM | 375.456 |
| 32 × 128 × 32 | 5 | 2448 | 4 | SMEM | 196.641 |
| 64 × 128 × 64 | 4 | 1360 | 3 | SMEM | 125.338 |
| 128 × 128 × 64 | 2 | 816 | 3 | SMEM | 89.686 |
| **128 × 256 × 64** | **1** | **408** | **3** | **SMEM** | **71.582** |
| 256 × 128 × 64 | 1 | 544 | 4 | Tensor | 88.285 |

选中项需要 96 KiB 共享内存和 40960 个寄存器。理论占用率为 12.5%，Tile 填充率为 67.71%，Wave 填充率为 91.89%。张量、HBM、L2、SMEM 分别需要 66.214、48.998、60.406、71.582 µs。结果由 SMEM 决定。原始 ideal 为 48.998 µs。

## 4. 在通用 Planner 中使用

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1024 --performance-model hardware_aware
ifsim analyze examples/models/qwen3.8-27b --device b200 --prompt 260 --output 4 --performance-model hardware_aware --kernel-details
ifsim search examples/models/qwen3.8-27b --device b200 --cards 1 --batches 1 2 4 --performance-model scenario --tensor-efficiency 0.9 --scalar-efficiency 0.9 --hbm-efficiency 0.9 --l2-reuse 0.95
```

```python
from ifsim import DEVICES, PROFILES, Model, Plan, predict, sensitivity, gemm_candidates

model = Model.from_hf("examples/models/qwen3.8-27b")
gpu = DEVICES["b200"]
profile = PROFILES["b200_sxm"]
tiles = gemm_candidates(260, 5120, 34816, gpu.hardware(), profile)
print(min(tiles, key=lambda x: x["us"]))
r = predict(model, device=gpu, prompt=260, output=4, performance_model="hardware_aware",
            execution_profile=profile, kernel_details=True)
print(next(k for k in r.chunk_report[0]["kernels"] if k["op"] == "gate_up"))
print(sensitivity(model, Plan(), "l2_reuse", [1, .95, .8], device=gpu))
```

- `--kernel-details` 在非理想模式输出 JSON。静态 Prefill 见 `chunk_report[].kernels`，Decode 见 `execution.decode_samples` 及样本权重。默认沿用中点近似，可用 `--exact-decode` 逐步计算。连续请求见 `timeline[].kernels`，长轨迹建议关闭明细。
- `logical_flops`、`logical_hbm_bytes`、`ideal_us` 和各资源时间均为单次值，汇总时乘 `count`。逻辑工作量保留在 `flops`、`hbm_bytes`。新增 `modeled_hbm_bytes`、`modeled_l2_bytes`、`modeled_smem_bytes`、`gemm_padded_flops`、`bound_*_ms` 和 `ideal_local_ms`。`ideal_local_ms` 固定当前分组做对照，完整策略对比应重新运行各模式。
- `analyze` 中的连续临界行数仍以理想算力与 HBM 为基础，标记为 `ideal_tensor_hbm`。分析 Tile 阶梯请直接扫描行数。效率范围为 (0, 1]，L2 重用率范围为 [0, 1]。未指定情景系数时均为 1。
- 在仓库根目录执行 `python examples/models/qwen3.8-27b/roofline.py` 生成 `b200-tiles.csv`、`b200-roofline.csv` 和 `b200-execution.json`。配置文件可用 `--execution-profile examples/models/qwen3.8-27b/b200-execution.json` 载入。
