# 架构与计算约定

## 数据流

```text
形状、精度、局部路由
         ↓
  kernels.py  →  Work(FLOPs, HBM 字节, 链路字节)
                       ↓  .on(Hardware)
                   Estimate
                       ↓  serial_seconds
                   串行阶段耗时
```

1. **算子层**只统计一张卡实际承担的工作。调用方先完成 TP、EP 等分片，再传入局部维度。
2. **硬件层**提供 tensor、scalar（FLOP/s）、hbm、link（Byte/s）。分开保存硬件和工作量，便于用相同输入比较不同 GPU。
3. **估时层**对每个算子计算三项时间，假设资源可理想重叠，取最大值。内部使用秒，结果的 `us` 为微秒。
4. **组合层**对串行算子逐个取最大值后求和。多卡同步阶段应取最慢卡的时间，不能把所有卡的耗时相加。

## 1.2 状态和特殊函数

`kernels.py` 同时导出 `hybrid_kernels.py` 的算子。`Work.state_bytes` 描述常驻容量，状态读写已包含在 `hbm_bytes` 中。`Work.special` 按名称记录特殊函数和比较次数，未指定对应硬件吞吐时不参与耗时计算。详见[混合模型](hybrid.md)。

## Roofline 模型

```text
计算时间 = FLOPs / 峰值算力
访存时间 = HBM 字节 / 显存带宽
通信时间 = 链路字节 / 单向带宽
单算子时间 = max(计算时间, 访存时间, 通信时间)
串行总时间 = Σ 单算子时间
```

对同时建模计算和访存的算子，算术强度为 FLOPs / HBM 字节。H100 BF16 的分界点约为 295.2 FLOP/Byte（989 ÷ 3.35）。强度更低时访存时间更长。

## 硬件与精度

内置 H100 使用 [AISim H100 SXM 参数](https://github.com/ai-dynamo/aisim/blob/949b38b8/python/aisim/src/aisim_core/systems/h100_sxm.yaml)。下例切换至 FP8 峰值，并用统一的单字节矩阵估算。

```python
from ifsim import Hardware, gemm

gpu = Hardware(tensor=1978e12, scalar=67e12, hbm=3.35e12, link=450e9)
print(gemm(128, 4096, 4096, width=1).on(gpu))
```

width 只改变存储量，算力由 Hardware 决定。混合精度可为不同算子分别传入硬件配置。单个 GEMM 使用统一宽度，无法描述 FP8 输入和 BF16 输出混存。

## 组合示例

下面模拟每卡 32 个 Token 的局部输出投影、四卡归约及残差相加，依次执行。

```python
from ifsim import H100, gemm, collective, elementwise, serial_seconds

projection = gemm(32, 4096, 1024)
sync = collective("all_reduce", 32 * 4096 * 2, 4)
residual = elementwise(32 * 4096, inputs=2)
print(serial_seconds(H100, projection, sync, residual) * 1e6)
```

如果投影受计算限制而归约受通信限制，先合并工作量再取最大值会漏掉串行等待。若后端融合了残差操作，应先扣除省去的读写。

## 范围与扩展

V1.0 还提供从配置到部署搜索的路径。底层 Work 由两条路径共享。

| 模块 | 输入 → 输出 |
| --- | --- |
| [config.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/config.py) | HF JSON、硬件参数、并行度 → Model、Device、Plan |
| [blocks.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/blocks.py) | 当前卡形状 → 算子序列、常驻参数量 |
| [planner.py](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/planner.py) | 逐层模型 → 各阶段显存、TTFT、TPOT 和全局吞吐 → 可行解排序 |
| [命令行](search.md) | predict / search → 表格或 JSON |

静态批次估算未加入请求调度、启动延迟、利用率校准和排队时间。

新增算子时，在 `kernels.py` 返回 Work，导出到 `__init__.py`，再添加同名文档页和导航。文档构建会从示例提取字面参数，调用当前函数并嵌入结果和源码。

[核心实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/core.py) · [AISim SOL 定义](https://github.com/ai-dynamo/aisim/blob/949b38b8/crates/core/src/perfmodel/operators/base.rs#L54)
