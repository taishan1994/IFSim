# IFSim v2 理论建模与验证

以下示例使用 `import ifsim as s`。时间使用毫秒，容量使用字节。所有结果依赖输入假设，不包含实测校准。

## v2.0.1 逐层参数与缓存统计

`analyze` 按编译后的每层几何在单逻辑副本上统计权重，分开列出本地各级驻留、存储和 KV。SwiGLU 每层增量为 3 × hidden × Δintermediate。GDN 状态不随位置线性增长。混合层不再套用单一投影拐点。用 `experiment={'architecture':{'layers':specs}}` 覆盖并查看 `layers`。
