# 模型级 Chunked Prefill 与混合批次

需要按不同到达时间、输入与输出长度模拟补位和抢占时，请使用 [Continuous Batching](continuous.md)。

IFSim 1.4 把长提示切成多轮。每一轮从 Embedding 开始，走完所有 Decoder 层，更新缓存后才执行下一轮。已有请求可以在同一轮各生成一个 Token。选择块大小时，需要同时看新请求等首个 Token 的时间、已有请求等待下一次输出的时间，以及模型工作区。

## B200 单卡示例

Qwen3.8-27B 文本主干，BF16 权重和 KV，1 个新请求，8192 输入、1024 输出。混跑列额外加入 8 个历史长度为 8192 的已有请求，每轮各生成一个 Token，在新请求得到首个 Token 后退出。GDN 内部块长固定为 64。每卡预留 2 GiB，表中工作区只含 activation。下表由当前 Planner 在构建时计算。

<!-- chunk-table -->

如果已有请求最长允许等待 20 ms，表中 512 是满足条件且新请求 TTFT 最短的候选。单请求时从整段改成 2048，工作区从 993.5 MiB 降为 248.375 MiB。继续减到 128，主干线性层需要执行 64 次，权重流量令 TTFT 上升。这个选择取决于硬件、精度、批量及目标。

```bash
ifsim predict examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1024 --prefill-chunk-size 2048 --gdn-chunk-size 64 --chunk-report
ifsim predict examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1024 --prefill-chunk-size 2048 --decode-batch 8 --decode-history 8192 --max-num-batched-tokens 2056 --chunk-report
ifsim search examples/models/qwen3.8-27b --device b200 --cards 1 --batches 1 --prompt 8192 --output 1024 --decode-batch 8 --decode-history 8192 --chunk-sizes 128 256 512 1024 2048 4096 8192 --max-mixed-ms 20 --objective latency
```

运行 `python examples/models/qwen3.8-27b/b200_chunks.py` 在示例目录生成 b200-chunks.csv 与 b200-rounds.csv，分别保存方案汇总和逐轮耗时。复算时使用同一提示长度和相同 GDN 块长。

## 两个分块参数与缓存

| Python 参数 | CLI | 含义 |
| --- | --- | --- |
| prefill_chunk_size | --prefill-chunk-size | 每轮每条新请求最多处理的 Token，默认整段 |
| gdn_chunk_size | --gdn-chunk-size | Delta Rule 内部块长，默认 64，保留旧名 --chunk |
| max_num_batched_tokens | --max-num-batched-tokens | 每副本每轮总 Token 预算，默认 16384，含已有请求 |
| cached_tokens | --cached-tokens | 每条提示已经算过的长度，默认 0，假设对应 KV、卷积和递归状态可直接读取 |
| prefix | --prefix | 多条请求按完整 KV 页共享存储，不自动跳过计算 |
| block | --block | KV 页大小，与模型和 GDN 的分块独立 |
| decode_batch | --decode-batch | 每副本已有请求数，默认 0 |
| decode_history | --decode-history | 已有请求首轮之前的历史长度，默认 0 |
| decode_steps | --decode-steps | 已有请求剩余步数，默认仅覆盖 Prefill 轮次 |

前台批量 B 由 Plan.batch 或 --batch 指定。给定提示长度 S、已算历史 L、当前已有请求数 D、分块上限 C 和预算 T，一轮的每请求新增长度 q 和合批矩阵行数 M 为

```text
q = min(S − L, C, floor((T − D) / B))
M = Bq + D
下一轮历史 = L + q
```

默认总预算为 16384。Python 显式传入 `max_num_batched_tokens=None` 可取消总预算。单请求块长默认不额外设限。每条前台请求至少取得一个位置，余数留空。已有请求每轮各推进一步，全部退出后释放预算。例如 B=2、D=4、T=12、S=17，已有请求再执行两步，前台每条依次处理 4、4、6、3 个位置。输入长度包含缓存命中的位置。至少保留一个新位置，所有待取 Logits 的位置都必须未命中。

## 一轮内部如何计费

### 线性层与通信

对同一投影，前台和已有请求拼成 M 行，执行一次本地矩阵乘法。权重按每轮读取一次建模。每次跨轮重读增加流量，常驻参数量不随轮数增加。MoE 按该轮 Token 数重新估算专家覆盖。TP、EP 和 PP 的通信以每轮实际行数计入，链路时间遵循[多机拓扑](distributed.md)。

默认只在最后一轮给每条前台请求做一次 LM Head。若保留最后 J 个位置，每轮投影数为 B 乘以当前区间与最后 J 个位置的交集长度，再加 D。取 0 表示保留全部位置。混跑示例的四轮投影行数为 8、8、8、9。缩放、转换与临时缓冲沿用[量化模型](precision.md)。

### 普通注意力与 Gated GQA

新查询只与本请求的历史和块内因果位置配对，已有请求独立读自己的历史。设查询头数 H、头维 d、已有请求历史 A。无窗口的有效工作量为

```text
前台配对数 = B × [qL + q(q+1)/2]
已有请求配对数 = D × (A+1)
主要 FLOPs = 4Hd × (前台配对数 + 已有请求配对数)
```

滑动窗口对每个查询取可见长度上限。前台历史部分按每轮读取一次计，新增 KV 计一次写入；已有请求当前 K/V 在片上参与计算并单独写缓存。分块前后的总有效因果配对数相同，但历史 KV 会跨轮重读。两条注意力核心分别取 Roofline，时间相加。

### GDN、MLA 与 DSA

GDN 在每轮内部按 [Chunk Delta Rule](kernels/chunk_gated_delta_rule.md) 重新补齐尾块。冷启动仅写状态，后续每轮读取上一轮的递归矩阵和卷积缓冲再写出。已有请求使用逐步递推。共享投影和门控，卷积与状态更新分开估算。48 层固定状态共 147.75 MiB，每增加一轮，每条前台请求按完整缓冲读写多搬运 295.5 MiB。

MLA 在 Prefill 重建当前块可用的历史潜变量和新增位置，已有请求走吸收投影的 Decode 路径。两者投影图不同，MLA 分支分别执行，FFN 仍合批。DSA 按新增查询与可见总长度计算索引分数，注意力配对数受 Top-K 截断。未模拟后端稀疏重建优化。

## 四轮手算核对

单卡 BF16，前台 1 条，无已有请求。每轮处理 2048 个位置，内部 GDN 分块为 64。

| 轮次 | 历史 | 线性层 ms | 注意力核心 ms | Delta 核心 ms | 历史 KV MiB | 轮耗时 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 44.556 | 0.367 | 0.443 | 0 | 50.039 |
| 2 | 2048 | 44.556 | 1.100 | 0.462 | 128 | 50.792 |
| 3 | 4096 | 44.556 | 1.833 | 0.462 | 256 | 51.525 |
| 4 | 6144 | 44.886 | 2.566 | 0.462 | 384 | 52.589 |

轮耗时还包括归一化、门控、卷积和其他算子。主干矩阵读取共 4 × 48,701,112,320 字节，末轮另读输出头 2,542,796,800 字节。TTFT 约 204.946 ms。分块使总历史 KV 额外读取 768 MiB。

## 如何解读报告

```python
from ifsim import DEVICES, Model, Plan, analyze

m = Model.from_hf("examples/models/qwen3.8-27b")
r = analyze(m, Plan(batch=1), device=DEVICES["b200"],
            prompt=8192, output=1024, prefill_chunk_size=2048,
            gdn_chunk_size=64, cached_tokens=1024,
            decode_batch=8, decode_history=8192, decode_steps=100,
            max_num_batched_tokens=2056, quant="nvfp4",
            kv_dtype="fp8", kv_group_size=128, exact_decode=True)
print(r["schedule"])
for row in r["prediction"]["chunk_report"]:
    print(row["history"], row["query"], row["ms"], row["history_read_bytes"])
```

- ttft_ms 是前台首 Token 等待时长，等于所有 Prefill 轮次之和。chunk_report 逐轮保存 ops_ms、矩阵字节、历史读取、状态读取、通信和总耗时。background_core_ms 只含独立执行的已有请求核心，不含共享矩阵。
- mixed_tpot_ms、mixed_max_ms 统计已有请求参与 Prefill 时每轮的平均和最大服务间隔。默认已有请求在前台得到首 Token 时退出。此后 tpot_ms 是前台输出第 2 个 Token 起的平均间隔。指定更长 decode_steps 时，已有请求在后续 Decode 中继续合批，直到退出或前台完成。默认分批量区间取中点，--exact-decode 逐步平均。
- output_tps 只计前台输出。combined_output_tps 还计入同一观测窗口内的已有请求输出。不同块长默认会令已有请求推进不同步数，比较固定工作量时请指定相同的 decode_steps。search 的吞吐目标按前台吞吐排序，--max-mixed-ms 限制 Prefill 混跑的最大轮间隔，--max-tpot-ms 限制前台后续平均间隔。
- 显存按每段最大工作区预留，线性层按峰值 M，内部 GDN 临时矩阵按最大补齐块长。KV 与状态为保守容量预算，前台按完整输入加输出，已有请求按初始历史加实际执行步数，不提前回收。驻留容量只算一次。背景请求跨入前台 Decode 时，不报告单一历史长度的 KV 交点。

这是同步批次的理论模型。两组内各自等长，已有请求一起进入、一起退出。没有模拟随机到达、任意异长的连续补位、排队、抢占、前缀查找与状态复制、内核启动或真实硬件利用率。最长轮间隔不等于线上 P99。
