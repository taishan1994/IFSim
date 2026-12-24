# IFSim
大模型推理算子的纯 Python 理论估算工具，提供 12 类算子与串行组合。无需 GPU 或实测数据库。

[中文文档](https://taishan1994.github.io/IFSim/) · [架构设计](docs/architecture.md) · [算子索引](docs/index.md)

## 快速开始

Python 3.10+，在仓库根目录运行 `python -m pip install -e .`。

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
