# IFSim
纯 Python 大模型推理性能分析。读取本地 Hugging Face 配置，估算各卡显存、首 Token 时间、解码速度，搜索 TP / PP / DP / EP 方案。无需 GPU 或实测数据库。

[中文文档](https://taishan1994.github.io/IFSim/) · [架构设计](docs/architecture.md) · [算子索引](docs/index.md)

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
