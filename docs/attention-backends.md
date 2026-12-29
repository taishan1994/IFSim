# FlashAttention、PagedAttention 与 Split-KV

结合 CP、PCP 或 DCP 部署时，参阅[分片迁移、嵌套 Split-KV 和 MLA 计算实例](sharded-kv.md)。

单卡 B200、Qwen3.8-27B、BF16、1 个请求、输入 8192、输出 1024。在下文的硬件假设下，从 PagedAttention 改成 8 分区，整模型 TPOT 从 **8.0802 ms 降到 7.1966 ms**。如果一个 CTA 就能充分利用设备，结论反过来。应先看 Decode 的并行度假设，再选分区数。

## 选择计算路径

| Planner 的 `attention_backend` | Prefill | Decode |
| --- | --- | --- |
| `ideal`（默认） | [原有逻辑工作量](kernels/attention.md) | 原有逻辑工作量 |
| `flash` | 因果分块和在线 Softmax | 单行查询，按 KV 块扫描 |
| `paged` | 分块并查询页表 | 分块并查询页表 |
| `split_kv` | 与 paged 相同 | 沿上下文分区，必要时另做归约 |

`performance_model` 独立决定[资源和带宽模型](execution.md)。默认没有硬件配置时只计计算与 HBM，硬件感知模式还计 L2、共享内存和可选的特殊函数单元。所有路径都能在 CPU 上分析，无需下载权重或采集耗时。

在仓库根目录运行，固定分区用 `--kv-splits 8`，搜索时改用候选列表。两者互斥。搜索为整个配置挑选一个分区上限。默认按代表性位置估算 Decode，跨分区或跨页边界时可加 `--exact-decode` 逐步计算。

```bash
ifsim search examples/models/qwen3.8-27b --device b200 --cards 1 --batches 1 --prompt 8192 --output 1024 --performance-model hardware_aware --attention-backend split_kv --kv-split-sizes 1 2 4 8 16 --block 16
```

```python
from ifsim import DEVICES, Model, predict

model = Model.from_hf("examples/models/qwen3.8-27b")
r = predict(model, device=DEVICES["b200"], prompt=8192, output=1024,
            performance_model="hardware_aware", attention_backend="split_kv",
            attention_q_tile=64, attention_kv_tile=64, block=16,
            page_entry_bytes=4, kv_splits=8, exact_decode=True)
print(r.ttft_ms, r.tpot_ms, r.decode_ms["attention"],
      r.decode_ms.get("split_kv_reduce", 0))
print(r.decode_work["attention_workspace_bytes"])
```

## FlashAttention 如何计数

以单层、单个 TP 分片内相同长度的一组请求为单位。B 是请求数，H 和 G 分别是本地查询头和 KV 头数，d 是头维度，h 是已有历史，q 是新增查询数，W 是滑窗长度，无滑窗时取 h+q。第 i 行能看到的键数为 min(h+i+1, W)。有效位置对总数为

$$
P=BH\sum_{i=0}^{q-1}\min(h+i+1,W)
$$

对 Prefill 的每个查询块 [i,j)，取所有行可见键的并集 [a,b)，从 a 开始切 KV 块。末块和对角块按完整矩形计矩阵运算。默认查询块 M 和 KV 块 N 都为 64，Decode 固定 M=1。

$$
a=\max(0,h+i+1-W),\quad b=h+j,\quad T_{ij}=\left\lceil\frac{b-a}{N}\right\rceil
$$

$$
P_{\mathrm{pad}}=BH MN\sum T_{ij},\qquad F_{QK+PV}=4dP_{\mathrm{pad}}
$$

例如无历史的 128 行 Prefill，每头先算 1 块，再算 2 块。有效位置对为 8256，实际按 12288 个位置做两次矩阵乘。掩码位置不计入 Softmax。分块保留行最大值、指数和与输出分子，省去把完整分数矩阵写回 HBM 的流量。

令 U 为每行与非空 KV 块相交次数之和，含所有请求和头。s 为有效分区数，每行每分区从首块初始化，随后更新旧状态的次数为 R。下式是标量操作的近似计数，依次覆盖有效分数处理、旧状态重缩放和单分区最终归一化。

$$
R=U-BHqs,\qquad F_{\mathrm{scalar}}=4P+(d+3)R+BHqd\,\mathbf{1}_{s=1}
$$

主核另记录 P+R 次指数和单分区时 BHq 次倒数。只有配置 `sfu_gops` 才为它们单独计时。每个 CTA 按一块 BF16 Q 和两块 BF16 K、V 占用 2d(M+2N) 字节，超过硬件配置的每 CTA 或每 SM 容量时剔除候选。此模型没有加入流水线多缓冲和寄存器溢出。

## PagedAttention 的容量与访问

`block` 是一页容纳的 token 数，默认 1，本例为 16。它和 KV 计算块 N 可独立设置。对非空的绝对位置区间 [a,b)，访问页数为

$$
D(a,b)=\left\lfloor\frac{b-1}{block}\right\rfloor-\left\lfloor\frac{a}{block}\right\rfloor+1
$$

空区间返回零。例如页长 4，历史区间 [7,11) 要查两页。每个查询头的 CTA 按历史区间查表，相邻 KV 块共用已查地址。分区跨同一页时分别计费。当前写入区间 [h,h+q) 每个请求另查一次所覆盖的页，默认每条 4 字节。

- **容量**按逻辑页数乘表项宽度，每个含 Attention 层的 PP 阶段存一份。共享前缀可以共用物理页，各请求仍持有页表引用。页尾空位影响容量。
- **流量**只读有效历史行。每头每行 K 和 V 共 2(dw+c) 字节，w 为缓存元素宽度，启用分组量化时每个 K 或 V 的比例因子占 c = 2 ceil(d/group_size) 字节，否则为零。Prefill 当前 K、V 以 BF16 读取，按缓存格式写一次。Decode 当前 K、V 在片上，写入沿用独立 `cache_store`。
- **重复读取**按查询头与查询块累加实际 KV 加载量 L，按 KV 头去重得到必需量 C。A 包含 Q、主核输出或临时写入、Prefill 缓存写入及页表访问。复用率 ρ 对应 `Scenario.l2_reuse`，默认 1。

$$
B_{\mathrm{L2}}=A+L,\qquad B_{\mathrm{HBM}}=A+C+(1-\rho)(L-C)
$$

共享内存按解压后的 Q、K、V 各写入和读出一次估算，每个分区重新加载 Q。分页增加的字节只有在对应资源成为瓶颈时才会改变耗时。未模拟随机访存惩罚、地址转换延迟或真实缓存命中率。

## Split-KV 如何合并

Decode 的有效长度 L 包含当前 token。请求分区数 S 默认 4，实际 s 不超过 KV 块数。将有效区间平移到从零开始，分区边界为

$$
s=\min(S,\lceil L/N\rceil),\qquad x_i=\lfloor iL/s\rfloor,\quad 0\le i\le s
$$

每段独立向上取整 KV 块数。s=1 时与 paged 等价。否则每段写出 FP32 局部最大值、指数和及 d 维未归一化分子，工作区为 4BHs(d+2) 字节。归约核读回这些数据，输出 2BHd 字节的 BF16 结果。设第 i 段的三个结果分别为 m、ℓ、U 的下标项，则

$$
m=\max_i m_i,\qquad O=\frac{\sum_i e^{m_i-m}U_i}{\sum_i e^{m_i-m}\ell_i}
$$

每头归约计 (s−1)+s+(2s−1)(d+1)+d 次标量操作、s 次指数和一次倒数。各层和串行请求组复用同一工作区，容量取峰值，流量按调用次数累加。

### 并行度与时间

Decode 主核假设 BHs 个 CTA，达到 K 个 CTA 后资源饱和。K 默认取硬件配置的 SM 数，无配置时取 1，可用 `attention_saturation_ctas` 覆盖。Prefill 的利用系数固定为 1。主核各资源耗时取最大值，归约存在数据依赖，独立取最大值后相加。

$$
f=\min(1,BHs/K),\qquad t_{\mathrm{decode,attn}}=\frac{\max_r t_{\mathrm{core},r}}{f}+\max_r t_{\mathrm{reduce},r}
$$

这是并行度随 CTA 数线性增加的假设。没有实测校准，也没有对归约套用分区加速。模型未计 CUDA 启动开销和具体实现的跨 CTA 同步。

## B200 逐项复算

运行 `python examples/models/qwen3.8-27b/attention_backends.py` 可在同目录生成 `b200-split-kv.csv` 和 `b200-attention.csv`。前者固定第一次 Decode 的历史长度 8192，仅算一层 Attention 主核与归约。后者计算整个模型，包括 16 层完整 Attention、GDN、投影、缓存写入和其他算子。

单层 B=1、H=24、G=4、d=256。历史 KV 必读 4 × 8192 × 2 × 256 × 2 = 32 MiB。按 24 个查询头加载是 192 MiB。单分区页表查询 24 × 512 + 1 = 12289 次，共 49156 字节。8 分区时 192 个 CTA 超过示例的 148 个 SM，临时结果为 24 × 8 × 258 × 4 = 198144 字节。

| 分区 | CTA | K=148 主核 μs | 归约 μs | K=148 合计 μs | K=1 合计 μs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 62.07949 | 0 | 62.07949 | 10.06694 |
| 2 | 48 | 31.04164 | 0.00803 | 31.04967 | 10.07559 |
| 4 | 96 | 15.52271 | 0.01446 | 15.53718 | 10.08325 |
| 8 | 192 | 10.07124 | 0.02733 | 10.09857 | 10.09857 |
| 16 | 384 | 10.07616 | 0.05306 | 10.12922 | 10.12922 |

整模型固定 `hardware_aware`，按 1023 次 Decode 平均得到 TPOT。首个输出由 Prefill 产生。输出吞吐包含首 token 等待时间。

| 后端 | TTFT ms | TPOT ms | 输出 tok/s | 分区工作区 KiB |
| --- | ---: | ---: | ---: | ---: |
| ideal | 261.463 | 7.099072 | 136.10 | 0 |
| flash | 266.067 | 8.080174 | 120.02 | 0 |
| paged 或 1 分区 | 266.067 | 8.080174 | 120.02 | 0 |
| 2 分区 | 266.067 | 7.552720 | 128.12 | 48.375 |
| 4 分区 | 266.067 | 7.289031 | 132.60 | 96.75 |
| 8 分区 | 266.067 | 7.196572 | 134.24 | 193.5 |
| 16 分区 | 266.067 | 7.197062 | 134.23 | 387 |

本例主核由共享内存带宽主导，因此 paged 相比 flash 多占 2304 字节页表，预测耗时相同。8 分区之后并行度已饱和，更多分区增加重复读 Q 和归约开销。两档差距远小于未建模的实现差异，无法据此确定真机最优分区数。

## 如何核对 Planner

- `execution["attention"]` 记录配置。`prefill_work` 和 `decode_work` 中的 `attention_pairs`、`attention_padded_pairs`、`attention_online_updates`、`attention_page_bytes` 和 `attention_workspace_bytes` 可核对计数。
- 用 `--kernel-details` 查看 `chunk_report`、`execution.decode_samples` 或 `timeline` 内的 `kernels`。主核 `attention` 明细给出有效分区、资源利用系数和单次耗时。逐核求和需乘 `count`，单列的 `split_kv_reduce` 只加一次。
- 混合批次按各组的历史长度、查询行数及阶段分别计价。Prefill 不拆分，Decode 可拆分。调度器用更新后的轮次耗时和峰值显存判断可行性。
- 新路径适用于 MHA、GQA 和 Gated GQA 的注意力部分。门控与 GDN 沿用原有算子。[MLA 与 DSA 的分块路径](latent.md)按模型配置自动选择。这里的分块规则用于比较理论工作量，不对应某个特定版本的 CUDA 内核。
