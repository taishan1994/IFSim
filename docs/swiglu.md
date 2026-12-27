# SwiGLU 与稠密 FFN

输入为 T 行、隐藏维 H。本地中间维 I 等于全模型 intermediate_size / TP。激活为 2 字节，权重宽度为 w。

| 步骤 | FLOPs | HBM 字节 |
| --- | ---: | ---: |
| Gate 与 Up 合并投影 | 4THI | 2wHI + 2T(H+2I) |
| SiLU 与逐元素乘法 | 只估流量 | 6TI |
| Down 投影 | 2THI | wHI + 2T(I+H) |

两次矩阵乘法共 6THI FLOPs。中间激活按两读一写计。三步分别估时再相加。常驻参数为 3HI。若后端将激活与投影融合，实际流量可能更低。

```python
from ifsim import H100
from ifsim.blocks import swiglu
for op in swiglu(128, 4096, 6144):
    print(op.name, op.weights, op.work.on(H100).us)
```

该例为 Qwen3‑8B 在 TP=2 下的局部 FFN。层输出另加一次 [AllReduce](kernels/collective.md)。

[查看 Python 实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/blocks.py)
