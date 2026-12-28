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

## v2.14.1 分开压力种子、选型种子和盲测

`traffic.seeds` 用于选型。`certify.stress_seeds` 与原顶层 `holdout_seeds` 同义，压力样本仍参与最差值、可行性和排名。两者只选一种写法。`certify.blind.seeds` 与前两组必须互斥。

```python
import ifsim as s
m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
rows = s.search(m, 1, device=s.DEVICES["b200"], prompt=16, output=4, batches=[1, 2],
    traffic=dict(qps=2000, duration_ms=10, warmup_ms=0, min_samples=1, seeds=[1]),
    certify=dict(variants={"base": {}, "late": {"integrated": {"host": {"outbound_ms": .1}}}},
        stress_seeds=[2, 3], blind=dict(seeds=[4, 5], reference="base",
        windows_ms=[20, 40], min_tail=100, draws=1000, confidence=.95)))
report = rows[0].metrics["certificate"]["blind"]
```

- 排序、区间门槛、Pareto 和保留数量都确定后，才冻结第一名的模型、并行方案、批量、分块、QPS、各场景参数与约束。只回放这一个入选者和可选的同网格参考方案。盲测失败会令 `blind.passed=False`，不改变 `status`、`worst`、入选名单或顺序。`frozen` 不含盲测种子。
- 每种子独立跑完整的到达、排队、接受路径及排空。自助抽样的单元是整条轨迹。配对差 $\Delta_i=y_{winner,i}-y_{reference,i}$ 按种子共同抽样，取均值分布的双侧分位点。报告的是各轨迹指标均值的区间，包括轨迹内 P99 的均值，不等于合并所有请求的 P99。种子少于两个或任何轨迹的已完成样本低于 `min_tail`，分别提示证据不足。默认 100 是报告门槛，不能保证精度。
- `cases[name].windows` 记录原时长和额外窗口。相同种子保持同一到达过程，记录两半窗口队列均值、积压、漂移、排空、丢弃和完成数。若末两个窗口均超过 `max_drift` 且各观测窗末积压严格增加，标记 `persistent_growth`。若早期超限而最后恢复，标记 `transient_growth`。丢弃造成的截流、单窗和样本不足单列。这些结论只适用于观察到的有限窗口。
- 复现最小例见 `tests/test_blind.py`。单批量 1、泊松 2000 QPS、10 ms 观测时，种子 1 的 8800 Token/s 在加入压力种子 2、3 后降到 6000。将 2、3 改为盲测，选型分数仍为 8800，独立轨迹均值为 6800。

## v2.14.2 带误差边界的分层筛选与灵敏度

`certify.screening={}` 开启分层筛选。库存数量、固定显存预留和静态主机传输下界可直接证明部分方案不可行。只有下界严格超过上限，才产生 `pruned` 和对应的 `proof`。中点预测只影响复核顺序，估算失败或估算显存过大均不证明不可行。旧 `refinement` 同样移除了中点显存淘汰。

```python
import ifsim as s
m = s.Model(128, 2, 8, 2, 16, 256, 512, 4096)
log = []
grid = dict(plans=[{}, dict(tp=2)], log=log,
    variants={"bf16": {}, "half": dict(quant="fp8", integrated=dict(kernel_us=.01))},
    screening=dict(priority="fast", critical=[1]),
    sensitivity=dict(bandwidth=[100, 2000, 8000], sfu_gops=[1, 1000000],
                     hit_rate=[0, .5, .9]))
xs = s.search(m, 1, device=s.DEVICES["b200"], prompt=16, output=4,
              batches=[1, 2], certify=grid)
c = xs[0].extensions["certificate"]
```

- `screening.priority` 可选 `fast`、`grid` 或 `capacity`。静态候选复核全部 Decode 位置，动态候选用完整事件调度。`critical` 中的批量始终复核。`top` 限制精算数量，`keep` 只限制返回数量。任何未决项都令 `exhaustive=False`，Pareto 排名只覆盖已复核集合。
- 对有限网格的最大可行并发或 QPS，区间下端是已通过的最大值，上端再并入未决候选的最大可能值。静态主机路径若有不可省略的延迟 $d>0$，单批 $B$ 个请求每个输出 $O$，有 $TPS\le1000BO/d$。未决点没有可证明上界时上端为 `None`。`error_tps` 是精算后与中点的差值，不用于推断其他形状。
- `sensitivity` 每次只改一个轴，所有点都沿用候选的模型、种子和约束。`sfu_gops` 修改细分算子特殊函数速率，`bandwidth` 是目标卡 HBM GB/s，`acceptance` 作用于标量投机接受率，普通解码是对照。`hit_rate` 给出可复用前缀上限，保留必要输出位置，受冷启、页面和快照约束，`realized_hit_range` 记录实现比例。`arrival_scale` 乘以开放流量的候选 QPS。
- 各采样点均参与最差情形约束和稳健 Pareto 比较。对同时可行的两个方案，若相邻非平局点的目标差异号，`flips` 记录区间。中间存在不可行点就中断比较。上例批量 1 在 100 至 2000 GB/s 间观察到 BF16 与 FP8 的排名翻转。只对已采样的有限网格作结论，不能据此断言连续空间只有一个交点。参数范围放在 `sensitivity`，整轨迹置信区间单列 `uncertainty`。
