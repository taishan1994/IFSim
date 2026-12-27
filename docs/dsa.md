# DSA 稀疏索引

[DSA 排序、随机访存与融合开销](dsa-costs.md)对比位置排序、离散 KV 读取和流式或预生成掩码的成本。

[滑动窗口 MLA 与 DSA 跨查询融合](window-fusion.md)提供稀疏位置示例、计算公式和融合行数搜索方法。

[MLA 与 DSA 分块建模及 B200 对照](latent.md)说明压缩缓存、因果索引、稀疏读取与 Split-KV 归约。下文保留默认 `ideal` 路径的公式。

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

[查看 Python 实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/blocks.py)
