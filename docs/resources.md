# 多层 Roofline、分块与性能拐点

在 Planner 中直接估算各算子的多级访存并搜索 Tile，参见[硬件感知模式](execution.md)。

## 资源时间与重叠

一个 Kernel 有多类资源开销。分别用每一层的实际假设流量除以该层速率。计算峰值由 Work.scalar 决定使用标量还是矩阵单元。

$$
t_{\min}=\max\left(\frac{F}{P},\frac{D_{\mathrm{HBM}}}{B_{\mathrm{HBM}}},\frac{D_{\mathrm{L2}}}{B_{\mathrm{L2}}},\frac{D_{\mathrm{shared}}}{B_{\mathrm{shared}}},\frac{V}{B_{\mathrm{link}}}\right)
$$

$$
t(\gamma)=(1-\gamma)\sum_r t_r+\gamma\max_r t_r
$$

γ=0 对应完全串行，γ=1 对应完全重叠。中间值是敏感性参数。已知依赖时，应使用[关键路径](unified.md#time)。

```python
from ifsim import H100, gemm, roofline

op = gemm(128, 4096, 4096)
print(roofline(op, H100, l2=(64*2**20, 8e12),
               shared=(128*2**20, 20e12), fraction=0.5))
```

这里的 L2 和共享内存分别假定搬运 64、128 MiB，带宽仅作示例。二元组为字节数与 Byte/s。省略时忽略该层，不能由一次 HBM 读取自动推断片上流量。返回值均为秒。

报告的 `--overlap` 在另一层次比较本地 Kernel 已累计的时间与通信时间，输出 full_overlap、serialized 和 partial。它不会改变基准 TTFT、TPOT 或搜索排名，避免把有依赖的通信强行隐藏。

## GEMM 何时转为算力受限

设 n、k 固定，激活宽度 a，权重宽度 w，R=P/B。由 2mnk = R[wkn + am(k+n)] 得

$$
m^*=\frac{Rwkn}{2nk-Ra(k+n)}
$$

分母不为正时，矩阵再高也达不到有限的计算分界点。

```python
from ifsim import H100, critical_rows, tiling

print(critical_rows(4096, 4096, H100))
print(tiling(129, 4096, 4096, tile=(128, 128, 64), sms=132, resident=1))
```

第一个调用给出连续临界行数，整数解向上取整。第二个例子需要 2 × 32 = 64 个 CTA。若假设 132 个 SM、每 SM 同时驻留一个 CTA，则一轮可容纳 132 个 CTA，槽位填充率约 48.5%。M 维 129 行要覆盖 256 行，按完整 Tile 计的有效元素比例约 50.4%。

## 两类填充率

$$
C=\lceil M/B_M\rceil\lceil N/B_N\rceil,\quad W=\lceil C/(N_{\mathrm{SM}}R_{\mathrm{resident}})\rceil
$$

$$
\eta_{\mathrm{wave}}=\frac{C}{WN_{\mathrm{SM}}R_{\mathrm{resident}}},\quad
\eta_{\mathrm{tile}}=\frac{MNK}{CB_MB_N\lceil K/B_K\rceil B_K}
$$

Wave 填充率衡量最后一轮空槽。Tile 填充率衡量边界填充浪费。两者都不等价于实测 SM 利用率，不能直接相乘作为峰值折扣。当前假设无 Split-K，驻留数由调用者提供。

[函数源码](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/hardware/roofline.py)
