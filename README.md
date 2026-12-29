# IFSim

IFSim 是一个纯 Python 大模型推理性能分析工具。读取本地 Hugging Face 配置和硬件规格，即可估算算子耗时、显存占用、首 Token 延迟和解码吞吐，搜索 TP、PP、DP、EP 和[上下文并行](docs/context-parallel.md)部署方案。无需 GPU 或实测数据库。

[中文文档](https://taishan1994.github.io/IFSim/) · [架构设计](docs/architecture.md) · [算子索引](docs/index.md#算子索引) · [开发日志](DEVELOPMENT.md)

## 快速开始

Python 3.10+，在仓库根目录运行 `python -m pip install -e .`。

```bash
python -m ifsim analyze examples/models/qwen3-8b --tp 2 --batch 4 --block 16 --prefix 128 --exact-decode --overlap 0.5
python -m ifsim predict examples/models/qwen3-8b --tp 2 --batch 4 --json
python -m ifsim search examples/models/deepseek-v32 --cards 8 --dtype int4 --batches 1 4
```

[部署搜索与输出解读](docs/search.md) · [端到端精细计价](docs/integrated.md) · [配置与硬件](docs/config.md) · [显存预算](docs/memory.md)

示例目录按用途组织。`examples/models/` 存放模型配置和模型专属算例，`examples/planner/` 存放 Planner、认证和架构搜索示例，`examples/serving/` 存放流量、Agent、Prefix Cache 与 PD 调度示例，`examples/distributed/` 存放上下文并行、KV 分片和迁移示例。脚本生成的 CSV、JSON 和图表与对应脚本放在同一目录。

示例为静态批次的理想估算，未校准实测，INT4 表示假设的权重存储格式。查看单个算子可使用以下 API。

```python
from ifsim import H100, gemm

result = gemm(128, 4096, 4096).on(H100)
print(result.us, result.bottleneck)
```

结果为单卡理想估算，单位为微秒。公式参考 [AISim](https://github.com/ai-dynamo/aisim/tree/949b38b8)，扩展和简化见每页适用范围。

## 模型分析示例

以 [Qwen3.8-27B](examples/models/qwen3.8-27b/config.json) 为例，估算单张 B200 上输入 8192、输出 1024 个 Token 时的 NVFP4 推理性能。

```bash
ifsim analyze examples/models/qwen3.8-27b --device b200 --prompt 8192 --output 1024 --quant nvfp4 --exact-decode
```

[混合模型拆解](docs/hybrid.md) · [量化与反量化](docs/precision.md) · [连续批处理](docs/continuous.md) · [跨副本调度](docs/dp-migration.md)

## 文档维护

版本更新统一记录在 [开发日志](DEVELOPMENT.md)。README 开头保留项目简介和快速开始。

```bash
python -m pip install -r requirements-docs.txt
python -m mkdocs serve
```

更新 main 后，维护者运行 `python -m mkdocs gh-deploy --strict` 发布到 gh-pages 分支。构建时 docs_hook.py 调用源码生成各算子的示例结果和实现片段。
