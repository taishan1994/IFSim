# IFSim

[跨 DP 调度、KV 迁移与异步复制](docs/dp-migration.md)用两张 B200 上的 Qwen3.8-27B 复算状态传输、重叠时间和吞吐。

[输出长度预测与 KV 跨卡迁移](docs/kv-migration.md)介绍在线分位数、迁移成本和 Planner 策略搜索，并给出 8 张 B200 上的两组理论算例。

[多 EP 持续批处理与跨卡调度](docs/ep-continuous.md)提供动态请求、热点变化、逐轮路由与 B200 调度对照。

[MoE 专家负载、Grouped GEMM 与 EP 流水线](docs/moe-pipeline.md)说明专家权重、分发缓冲、最慢卡耗时及可隐藏通信的计算方法。

[DSA 排序、随机访存与融合开销](docs/dsa-costs.md)对比位置排序、离散 KV 读取和流式或预生成掩码的成本。

[滑动窗口 MLA 与 DSA 跨查询融合](docs/window-fusion.md)提供稀疏位置示例、计算公式和融合行数搜索方法。

[MLA 与 DSA 分块建模及 B200 对照](docs/latent.md)说明压缩缓存、因果索引、稀疏读取与 Split-KV 归约。

[FlashAttention、PagedAttention 与 Split-KV 理论分析](docs/attention-backends.md)涵盖分块、页表、分区归约和 B200 整模型对比。

1.8 · [硬件感知 Roofline、Tile 和 Wave](docs/execution.md) 可在无 GPU 环境下比较理想、架构约束和条件假设三种估算。

1.7.1 · [调度预算](docs/chunked.md) 默认每副本每轮 16384 个 Token，Prefill 与 Decode 共用。可用 `--max-num-batched-tokens` 覆盖。

1.7 · [TTFT 与 TPOT 双约束](docs/dual-slo.md) 按首 Token 截止时间调整分块，逐请求检查两项目标。

1.6 · [动态 Chunk Size 与 TPOT 调度](docs/dynamic.md) 按每轮算子耗时选择分块，逐个检查输出间隔。

1.5 · [Continuous Batching](docs/continuous.md) 支持异长请求动态到达、排队补位、抢占重算和逐请求尾延迟分析。

1.4 · [模型级 Chunked Prefill 与混合批次](docs/chunked.md) 支持按轮分析、已有请求退出、Token 预算及分块搜索。
纯 Python 大模型推理性能分析。读取本地 Hugging Face 配置，估算各卡显存、首 Token 时间、解码速度，搜索 TP / PP / DP / EP 方案。无需 GPU 或实测数据库。

[中文文档](https://taishan1994.github.io/IFSim/) · [架构设计](docs/architecture.md) · [算子索引](docs/index.md)

[开发日志](DEVELOPMENT.md) · [1.2 混合模型分析](docs/hybrid.md) · [Qwen3.8-27B 示例配置](examples/qwen3.8-27b/config.json)

1.3 增加[量化与反量化 Planner](docs/precision.md)，支持 W4A16、W8A16、W8A8、NVFP4、算子和层级精度覆盖及 KV 分组缩放。

```bash
ifsim analyze examples/qwen3.8-27b --device b200 --prompt 8192 --output 1024 --quant nvfp4 --exact-decode
```

## 快速开始

Python 3.10+，在仓库根目录运行 `python -m pip install -e .`。

1.1 增加 [纯理论分析报告](docs/analysis.md)、[性能拐点与分块](docs/resources.md)、[跨机通信与扩展效率](docs/distributed.md) 和 [路由、分页、PD 分离与投机解码](docs/scenarios.md)。所有估算都可离线运行。

```bash
python -m ifsim analyze examples/qwen3-8b --tp 2 --batch 4 --block 16 --prefix 128 --exact-decode --overlap 0.5
python -m ifsim predict examples/qwen3-8b --tp 2 --batch 4 --json
python -m ifsim search examples/deepseek-v32 --cards 8 --dtype int4 --batches 1 4
```

[部署搜索与输出解读](docs/search.md) · [配置与硬件](docs/config.md) · [显存预算](docs/memory.md)

示例为静态批次的理想估算，未校准实测，INT4 表示假设的权重存储格式。查看单个算子可使用以下 API。

```python
from ifsim import H100, gemm

result = gemm(128, 4096, 4096).on(H100)
print(result.us, result.bottleneck)
```

结果为单卡理想估算，单位为微秒。公式参考 [AISim](https://github.com/ai-dynamo/aisim/tree/949b38b8)，扩展和简化见每页适用范围。

## 文档维护

```bash
python -m pip install -r requirements-docs.txt
python -m mkdocs serve
```

更新 main 后，维护者运行 `python -m mkdocs gh-deploy --strict` 发布到 gh-pages 分支。构建时 docs_hook.py 调用源码生成各算子的示例结果和实现片段。
