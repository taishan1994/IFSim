# DSA 稀疏索引

DeepSeek‑V3.2 在 [MLA](mla.md) 前使用索引器筛选历史位置。候选扫描与稀疏主注意力采用不同长度。

令 B 为批量，Q 为每请求查询数，T=BQ，L 为候选长度，N 为索引头数，D 为索引头维，w 为 KV 字节数。Prefill 时 Q=L=输入长度，Decode 时 Q=1、L=历史长度。

## 打分与筛选

分别投影索引查询、索引键和头权重。假设索引器跨 TP 复制，对候选进行全量打分。

```text
打分 FLOPs = 2TLND
打分字节 = (2TN + wBL)D + 4TL
筛选字节 = T[4L + 8 × min(L,index_topk)]
```

打分结果按 FP32 写出，再由 [Top‑K](kernels/topk.md) 读入。每个选中位置输出 4 字节分数和 4 字节索引。主注意力仅使用选中位置。

## 长上下文示例

当历史长度从 4096 增长到 8192，且 index_topk=2048，Decode 核心 MLA 配对数保持不变，索引打分量翻倍。额外 KV 存储为每行 D × w 字节。

这是全矩阵索引近似。未计因果剪枝、ReLU、头权重归约与分块选择带来的流量变化。

[查看 Python 实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/blocks.py)
