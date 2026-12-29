# 首 Token、解码和吞吐

默认一次预测处理一个同步批次。Prefill 使用 batch × prompt 个 Token，输出头只投影每条序列最后一个位置。Decode 每次处理 batch 个 Token。启用[分块和混合批次](chunked.md)后，TTFT 按轮累加，已有请求的混跑间隔与前台 TPOT 分开报告。

## 指标定义

令 O 为输出长度，R 为全局请求数。时间均为毫秒。

```text
TTFT = Σ Prefill 各算子耗时
TPOT ≈ 中间上下文长度的单步 Decode 耗时
请求总时间 = TTFT + (O−1) × TPOT
全局输出 tokens/s = 1000 × R × O / 请求总时间
```

首个 Token 由 Prefill 产生。O=1 时没有 Decode，TPOT 为 null。其余步骤的位置从 prompt+1 到 prompt+O−1，取中间一个或两个位置的平均时间。若跨越滑动窗口、稀疏上限或 Roofline 拐点，近似值可能偏离逐步平均。

可使用 `--exact-decode` 或 `exact_decode=True` 遍历所有位置求平均。计算开销随输出长度线性增加，算子本身仍按理论模型估时。

## 定位耗时来源

```python
from ifsim import Model, Plan, predict
r = predict(Model.from_hf("examples/models/qwen3-8b"), Plan(tp=2, batch=4))
for phase in (r.prefill_ms, r.decode_ms):
    for name, ms in sorted(phase.items(), key=lambda x: -x[1])[:5]:
        print(name, round(ms, 4))
```

同名 Kernel 跨层累加，单位毫秒。每个 Kernel 先取资源时间最大值，再对串行阶段求和。DP 副本同时处理独立请求，吞吐乘以副本数，延迟不乘。

## 如何解读

默认结果描述理想静态批次，不计入排队、采样、分词、网络请求、算子启动和利用率损失。可用[连续批处理](continuous.md)回放动态负载，用 [CUDA Graph 与 Stream](cuda-streams.md)比较逐内核提交、首次捕获及后续回放对 TTFT 和 TPOT 的影响。若 fits 为 false，时间仅供诊断，不能作为可部署性能。

[计算实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/execution_engine/compiler.py)
