# 路由、缓存和生成优化

## MoE 专家覆盖率

E 个专家，每个 Token 独立地均匀选择 K 个互异专家。某个专家一次都未命中的概率为 (1−K/E) 的 T 次方，因此

$$
K\le A\le\min(E,TK),\qquad \mathbb E[A]=E\left[1-(1-K/E)^T\right]
$$

```python
from ifsim import expert_coverage, pages
print(expert_coverage(256, 8, 32))
print(pages([33, 47], block=16, row_bytes=1024, prefix=20))
```

第一例最少命中 8 个，均匀期望约 163 个，最大 256 个。默认 `--routing maximum` 采用最大覆盖，`--routing uniform` 用组内总 Token 数计算期望后均分到 EP。只改变专家权重读取流量，不改变常驻容量。期望流量下的时间不等于真实随机延迟的数学期望。不同卡的热点和排队仍未模拟。

## 分页与前缀共享

对长度为 S 的请求，块长为 B 时需 ceil(S/B) 个块。R 条请求共享相同的前缀 C 时，只复用完整块，节省 (R−1) × floor(C/B) 个块。

第二例原本需要 3+3 个块，复用 1 个后剩 5 个块。共分配 80 KiB，节省 16 KiB，尾块填充 16 KiB，碎片率为 20%。row_bytes 表示每个位置占用的完整字节数。

在 predict、analyze、search 中传 `--block 16 --prefix 128` 可改变 KV 容量计算。prefix 只在同一副本的请求间共享，不能超过 prompt，滑窗模型不接受共享。仅改变存储，不跳过 Prefill 计算。默认 block=1、prefix=0。

## Prefill 与 Decode 分离

```python
from ifsim import disaggregated, speculative
print(disaggregated(0.04, 0.20, 500_000_000, 50e9, decode_workers=4))
for p in (0.5, 0.7, 0.9, 1):
    print(p, speculative(4, p, draft_s=0.001, verify_s=0.008, baseline_s=0.005))
```

首例把一个请求拆成 Prefill、传输缓存、剩余 Decode。传输 500 MB 用时 10 ms，单请求无排队时间为 250 ms。各段能力分别为 25、100、20 请求/秒，系统稳态上限受 Decode 限制。

$$
t_X=\alpha+D_{\mathrm{KV}}/B,\quad
\lambda_{\max}=\min(n_P/t_P,1/t_X,n_D/t_D)
$$

每个 worker 一次服务一个请求，传输共用一个队列。多请求批量时需先换算服务能力，不能直接将一个批次的耗时当作单请求独占耗时。

## 投机解码

假设一次草拟 K 个 Token，每一位置在前序均接受条件下的接受概率恒为 p，并允许目标模型额外输出一个 Token。

$$
\mathbb E[L]=\sum_{j=0}^K p^j,\qquad
S=\frac{\mathbb E[L]t_{\mathrm{base}}}{Kt_{\mathrm{draft}}+t_{\mathrm{verify}}+t_{\mathrm{extra}}}
$$

p=1 时平均产出 K+1。上例每轮耗时 12 ms，要超过基线，平均每轮须产出超过 2.4 个 Token。接受率是用户假设，函数不从模型配置猜测。这里的两个函数可独立使用。需要逐请求模拟 PD 时，通过 [PDConfig](pd.md) 启用通用 Planner 的事件回放。

[场景函数源码](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/validation/analytical.py)
