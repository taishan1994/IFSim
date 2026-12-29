# Qwen3.8-27B 单卡 B200 并发搜索

本页沿用 `ideal` 硬件上界。要同时比较硬件感知模型和逐 Token 间隔门槛，请打开 [128 点端到端验收图](acceptance.md)。

在本页的 1–32 并发网格内，**BF16 最多通过 9 个并发请求，NVFP4 最多通过 28 个**。两者的下一个档位都因最慢首 Token 超过 2 秒被淘汰。这里的结论依赖给定算力、访存与调度假设，未用实测数据校准。

## 调整时延上限

可改两项上限、切换纵轴，点击曲线附近或拖动滑块查看某一档。页面用已算好的 [64 个候选](data/b200-slo.csv) 重新筛选。只改变准入门槛，不改变排队或分块策略；若要改变策略，需用下方脚本重新执行 Planner。

<section class="slo-lab" aria-label="B200 并发与吞吐" data-grid='SLO_DATA'>
<div class="slo-controls">
<label>TTFT 上限 (ms)<input type="number" id="slo-first" min="0" step="any" value="2000"></label>
<label>TPOT 上限 (ms)<input type="number" id="slo-next" min="0" step="any" value="30"></label>
<label>纵轴<select id="slo-axis"><option value="output">输出 Token/s</option><option value="input">输入 Token/s</option><option value="ttft">最大 TTFT (ms)</option><option value="tpot">最大 TPOT (ms)</option></select></label>
<button id="slo-reset" type="button">重置</button>
</div>
<div class="slo-best" aria-live="polite"><div class="slo-bf16"></div><div class="slo-nvfp4"></div></div>
<svg viewBox="0 0 720 295" role="img" aria-label="各并发档位理论性能曲线"></svg>
<div class="slo-caption">实线与实心点表示达标，虚线与空心点表示超限。横轴为并发请求数。</div>
<label for="slo-index">查看并发 <strong id="slo-number"></strong> <span id="slo-count"></span></label>
<input type="range" min="1" step="1" value="9" id="slo-index">
<div class="slo-detail" aria-live="polite"><div class="slo-bf16"></div><div class="slo-nvfp4"></div></div>
</section>
<script defer src="../b200-slo.js"></script>

## 达标与淘汰的分界

|预设|并发|请求数|最大 TTFT (ms)|最大逐请求平均 TPOT (ms)|输入 Token/s|输出 Token/s|判定|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|BF16|9|90|1813.734|9.260|7625.12|953.14|达标|
|BF16|10|100|2022.271|9.568|8201.78|1025.22|TTFT 超限|
|NVFP4|28|280|1950.975|6.943|31958.95|3994.87|达标|
|NVFP4|29|290|2019.164|7.126|32254.99|4031.87|TTFT 超限|

把并发从 9 提到 10 后，BF16 的 TPOT 仍低于 30 ms。瓶颈来自新请求等待 Prefill。8192 个输入 Token 可以一次处理，但每轮预算 16384，最多容纳两个完整提示词。遇到后台 Decode，还要为这些请求留出本轮的 Token 预算。吞吐提升不足以抵消首 Token 违约。

## 只切换计价方式，选中的并发会变吗

同为 NVFP4，保持模型、单卡、请求到达规则、KV 类型、分块和时延上限不变。分别运行原模型和精细模型，候选限定为并发 26、27、28、29。每档仍有 10C 个请求，两种计算只更换算子和调度的计价规则。[下载 8 个候选的完整 CSV](data/nvfp4-boundary.csv)。

|并发|原 TTFT (ms)|精细 TTFT (ms)|原 TPOT (ms)|精细 TPOT (ms)|原输出 Token/s|精细输出 Token/s|
|---:|---:|---:|---:|---:|---:|---:|
|26|1891.205|1809.767|6.683|6.576|3850.88|3914.65|
|27|1962.197|1877.792|6.870|6.759|3890.70|3955.82|
|**28**|**2038.693**|**1950.975**|**7.058**|**6.943**|**3928.48**|**3994.87**|
|29|2109.828|2019.164|7.246|7.126|3964.27|4031.87|

同样是并发 28，原模型超过首 Token 上限 38.693 ms，精细模型余下 49.025 ms。两种模型都通过了 TPOT 约束。原模型在四档里选中并发 27，精细模型选中 28。这里改变的是理论预测和准入判断，不能将两档吞吐差当成更换推理软件带来的实测加速。

复算时运行下面的命令，按 CSV 中的 `quant` 列分组比较。`nvfp4_legacy` 使用原模型，`nvfp4` 使用自动精细模型。

```bash
python examples/planner/integrated.py --sweep --legacy --quant nvfp4 --batches 26 27 28 29 --csv boundary.csv --save boundary.json
```

## 如何计算

- **固定工作负载**。同一卡上执行 Prefill 和 Decode，批量上限与并发 C 相同。每个请求输入 8192、输出 1024，KV 为 BF16，chunk 上限为 8192，每轮最多 16384 个 Token。使用仓库的 Qwen3.8-27B 配置与 B200 峰值，TP、PP、DP、EP 均为 1。
- **闭环请求**。初始提交 C 个请求，每完成一个就补一个，总计 10C 个。使用普通 Continuous Batching，显式开启精细计价。未提供主机和网络时延，不额外加入这些时间。每个请求第一个输出来自 Prefill，随后有 1023 个解码间隔。
- **淘汰**。对每个请求计算首 Token 时间减到达时间，并用末 Token 减首 Token 再除以 1023。分别取全体请求最大值，要求二者同时不超过 2000 ms 与 30 ms。不使用平均 TTFT、P99 或最大相邻间隔替代这两个约束。
- **吞吐**。用末次交付时间减最早到达时间得到 T 毫秒。输入吞吐为 1000 × 10C × 8192 / T，输出吞吐为 1000 × 10C × 1024 / T。两者比值恒为 8。只在所有请求达标的候选中最大化输出吞吐。
- **适用范围**。全部枚举给定的有限网格，未推断更高并发或其他输入分布。开放流量的最大可持续 QPS 还要考察到达过程、排队、丢弃和稳定性，见[开放流量分析](traffic.md)。

## 在本地复算

先在仓库根目录运行 `python -m pip install -e .`，再选择一条命令。第一条快速复核一个边界，第二条重新执行全部 64 个候选。脚本只用 CPU 做理论计算，全量逐 Token 回放需要更长时间。

```bash
python examples/planner/integrated.py --sweep --quant bf16 --batches 9 10 --save edge.json
python examples/planner/integrated.py --sweep --quant bf16 nvfp4 --through 32 --csv b200-slo.csv --save candidates.json
```

CSV 保留已淘汰的时间与吞吐，完整 JSON 还给出候选日志与选中方案。按并发和精度检查 log 下的 cases.base 与 reasons，可核对每档决策。需要理解单个内核怎样改变整批时间时，参见[端到端精细计价](integrated.md)。
