# 纯理论分析报告

使用 `integrated=True` 时，报告的 `pricing.phases` 可以还原端到端耗时，参见[分项计算与逐轮核对](integrated.md)。

1.7.2 起，`sensitivity` 支持连续轨迹并报告实际请求数、峰值显存和目标达标率。扫描 prompt 或 output 时统一替换轨迹内每条请求的相应长度。1.8 新增[硬件配置与情景参数扫描](execution.md)。

1.4 的 `schedule` 汇总前台和已有请求的 Token 数、混跑间隔及合计吞吐，逐轮结果位于 `prediction.chunk_report`。扫描轴支持 `prefill_chunk_size`、`gdn_chunk_size`、`cached_tokens`、`decode_batch`、`decode_history`、`decode_steps` 和 `max_num_batched_tokens`。启用 Token 预算时，最大批量按块长固定的区间分别二分。详见[调度说明](chunked.md)。

IFSim 1.1 的分析命令只读本地配置。先在仓库根目录执行 `python -m pip install -e .`，然后运行：

```bash
python -m ifsim analyze examples/models/qwen3-8b --tp 2 --batch 4 --block 16 --prefix 128 --exact-decode --overlap 0.5
```

默认 H100、BF16、512 输入、128 输出、每卡预留 2 GiB。命令输出一个 JSON 对象。Python 函数 `analyze` 返回同一结构，批量上限由 CLI 额外调用 `max_batch` 计算。

## 读懂一份报告

<!-- analysis-example -->

| 字段 | 计算口径 | 该怎样使用 |
| --- | --- | --- |
| parameters.total | 全模型逻辑参数，去除绑权重复 | 比较模型结构，不乘副本数 |
| parameters.active_per_token | 一次前向访问的参数，未绑权的输入词表只取一行，输出头完整计算 | 和按整表统计的厂商口径可能不同 |
| resident_parameters_by_stage | 每个 PP 阶段一张卡的常驻参数 | 包含 TP 复制和词表填充，不能直接相加当作逻辑总数 |
| prediction.prefill_work、decode_work | 一条串行执行路径上各阶段本地 FLOPs、HBM、链路流量 | Decode 为每步平均量，未汇总所有副本 |
| prefill_top_ms、decode_top_ms | 同名操作跨层累计的前五项 | 先看时间占比再决定优化对象 |
| critical_projection_rows | 本地 QKV 或 MLA 的 q_up 单次矩阵乘法临界行数 | 向上取整。null 表示没有有限拐点 |
| kv_crossover_history | 历史 KV 读量与层内线性权重流量持平的长度 | 只用于普通注意力，排除 LM Head 和 Embedding |
| max_local_batch_capped_65536 | 本地批量二分搜索结果 | 0 为单条也放不下，达到上限只说明至少可容纳这么多 |

### 参数量怎样去重

稠密 SwiGLU 每层为 3HI，路由专家常驻为 3EHI，一条 Token 激活其中 3KHI。逻辑总数按单卡未切分的算子图统计。共享专家、路由器、词表和投影另加。GQA 投影总量为 2H(h+g)d，h、g 分别为查询和 KV 头数。

这是当前算子图涵盖的参数量，未建模的偏置、专用归一化、量化元数据和额外预测头不会自动计入。不能代替逐张量检查权重文件。

### 两个拐点的区别

[混合模型](hybrid.md) 另报 gdn_state_bytes，分母只含全注意力层的 KV 增量。混合模型的权重交点计入 LM Head，旧模型保留 1.1 的层内权重口径。扫描轴也支持 chunk 和 logits_to_keep。

投影临界行数来自[算术强度](resources.md)。KV 临界历史长度等于每步各层访问的矩阵权重字节数除以每个历史位置对应的 KV 字节数。后者已乘本地批量。若窗口或上下文先截断，`kv_crossover_reachable` 为 false。该标记只检查长度，显存约束仍要单独判断。

上例中，TP=2 使本地 QKV 输出宽度变成 3072，投影处理约 355 行时达到硬件分界点。Prefill 每卡处理 2048 行，而 Decode 只有 4 行。历史 KV 达到 23,552 个位置时两种流量持平，这并不代表整个模型的延迟恰好翻倍。

## 哪些是条件估算

- **结构计数**依赖图和形状。例如窗口为 4096、长度为 4097 时，[注意力](kernels/attention.md) 有 8,394,752 个因果配对。
- **理想边界**依赖给定字节量和峰值速率。完全串行只是同一组理想时间的对照，真实耗时可能更长。
- **场景估算**依赖指定的路由、缓存、拓扑或接受率。参数变化时应比较多个场景。模型不会自行产生实测利用率。

## 把业务约束加入分析

```python
from ifsim import Model, Plan, max_batch, sensitivity

m = Model.from_hf("examples/models/qwen3-8b")
p = Plan(tp=2)
print(max_batch(m, p, limit=2048, max_ttft_ms=300, max_tpot_ms=10))
for row in sensitivity(m, p, "batch", [1, 4, 16, 64]):
    print(row)
```

二分搜索假设固定方案下容量和耗时随批量非递减。扫描可改变 Plan 字段、硬件速率或 prompt、output、dtype、kv_dtype、routing、block、prefix、topology、reserve。每次仅改变一项，遇到 OOM 的结果只供诊断。

[报告实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/validation/analysis.py) · [多卡与扩展效率](distributed.md)
