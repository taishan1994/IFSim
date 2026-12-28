# 统一执行与搜索

本页记录各版本的理论假设与使用边界。运行 `python -m unittest discover -s tests -p test_unified.py` 复算逐版算例。所有延迟用 ms，容量用 B。

## v2.15.1 · 区分启用、执行、收费和核验

保留 `required`，在 `certify.evidence` 传入如 `[{"capability":"launch","level":"charged","request":"one"}]`。需开启 ledger 和追踪，建议使用 contract。按已提交批次、阶段、种子、Worker 和请求过滤正工作量，observed 包括影子事件，checked 另要求整条路径契约通过。缺少证据保守拒绝，批内共享耗时不逐请求累加。
