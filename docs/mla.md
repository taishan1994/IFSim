# MLA 潜在注意力

[滑动窗口 MLA 与 DSA 跨查询融合](window-fusion.md)提供稀疏位置示例、计算公式和融合行数搜索方法。

[MLA 与 DSA 分块建模及 B200 对照](latent.md)说明压缩缓存、因果索引、稀疏读取与 Split-KV 归约。下文保留默认 `ideal` 路径的公式。

令 B 为批量，N 为本地头数，r 为 kv_lora_rank，p 为 RoPE 维度，d 为非旋转维度，v 为值维度。每行缓存只保留 r+p 个元素，跨 TP 复制。

## Prefill

Q 经过可选降维与升维。KV 从隐藏层投影到 r+p，保存压缩缓存，再从 r 维重建每头的 K 非旋转部分与 V。

长度 S 的因果配对数为 S(S+1)/2。若使用 [DSA](dsa.md)，设 K=min(S,index_topk)，配对数变为 K(K+1)/2 + (S−K)K。

```text
核心 FLOPs = 2 × B × N × 配对数 × (d+p+v)
核心 HBM 字节 ≈ 4 × B × S × N × (d+p+v)
```

## Decode

用吸收形式计算。将每头查询的 d 维部分变换到 r 维，在潜在空间完成打分和聚合，最后再扩展到 v 维。L 为实际读取的历史位置数。

```text
查询变换 FLOPs = 2BNdr
核心 FLOPs = 2BNL(2r+p)
核心 HBM 字节 = BL(r+p) × KV 字节宽度 + 2BN(2r+p)
值变换 FLOPs = 2BNrv
```

例如 r=512、p=64，BF16 每个历史位置读取 1152 字节，按头共享一次。输入输出投影与缓存写入另计。此处采用逻辑布局，不含对齐填充、页表和真实内核重读。

[查看 Python 实现](https://github.com/taishan1994/IFSim/blob/main/src/ifsim/operators/blocks.py)
