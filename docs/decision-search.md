# 搜索与统计口径

本章沿用 [端到端精细计价](integrated.md) 的工作负载与单位约定。数值由模型、设备和显式假设推导。

## v2.14.0 统一搜索、能耗与成本分母

`predict` 接受 `billing`。在 `search` 最外层或 `certify`、`capacity`、`refinement`、`frontier` 的配置中给出 `billing` 时，四种入口统一调用相同的精确候选评估、SLO 与工作量检查、最差场景和 Pareto 逻辑。保持相同的 `plans`、`batches`、`multiple`、`variants`、`cases`、`objective` 和筛选条件，候选与排名相同。比较全部结果时给 `frontier` 传 `only=False`。不传 `billing` 时保留原有调用约定。

```python
import ifsim as s

m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
billing = dict(
    basis="inventory", inventory={"h100": 2, "b200": 1},
    watts={"h100": dict(idle=10, busy=100, loading=40, transfer=30),
           "b200": dict(idle=20, busy=200, loading=95, transfer=50),
           "Draft": dict(idle=5, busy=70, loading=35)},
    hourly={"h100": 2, "b200": 4, "Draft": 1},
)
rows = s.search(m, 3, prompt=16, output=4, device=s.DEVICES["b200"],
    pd=s.PDConfig(prefill_device="h100", request_count=1), batches=[1],
    experiment=dict(speculation=dict(k=2, acceptance=1, draft=m,
        draft_pool=dict(device="h100", workers=1))),
    objective="energy_per_token", billing=billing, certify=dict(plans=[s.Plan()]))
bill = rows[0].metrics["billing"][0]
```

已知的是输入假设，示例功率和价格仅用于演示。卡 $i$ 的状态为计算、加载、独占传输、空闲和未租用。计算与复制并发只记一次，加载时间覆盖启动及排队。能耗 $E=\sum_{i,s}W_{is}t_{is}/1000$，费用 $C=\sum_i p_i T_i/3600000+C_{tool}$，时长用毫秒。上例 P、D 和 Draft 的价格和为每小时 7，运行约 0.00090227 ms，得到约 0.00010630 J 和每有效 Token 0.00002657 J。

- `billing.basis` 默认 `inventory`，未租用的库存以空闲功率和完整价格计费。`rented` 只计实际占用。两种总量同时输出。若省略卡型库存，多出的卡按目标模型卡型计。功率和价格可以用标量、角色、卡型或 `default` 声明。传输功率未单列时沿用忙时功率，出现其他缺失项则对应总量为 `None`。
- PD 在各事件边界累计每张卡的状态。共享池同一物理端点只记一次，流水有内核时间表时按阶段计。静态同步模型按模型组占用，独立连续批按物理阶段忙区间并集，普通开放流量按副本汇总。独立 Draft 计入启动、弹性租期和计算，PD 还单列控制消息独占传输。CPU、电源转换、制冷和机外网络未另计能源。
- 分母取达标请求或任务及其有效输出，Agent 使用最终输出。开放流量使用观测窗到达队列，资源从启动计到排空。每种子保留一个 `billing` 条目。`cost`、`energy`、`cost_per_token`、`energy_per_token` 分别按每有效请求或每有效 Token 排序。支持 `max_cost_per_good`、`max_cost_per_token`、`max_joules_per_good`、`max_joules_per_token`。分母为零或假设缺失时不能通过相应约束。证书 `binding` 给出各最差指标的场景和种子。
