# 缓存链路仲裁与 Agent 多轮复用

多父汇合、工具耗时分布和预取收益，参见[Agent DAG 与任务级联合搜索](agent-dag.md)。

在 Qwen3.8-27B 的四请求示例里，最后一轮能匹配 1280 个 token，Planner 只读了 1024 个。剩下的一个块与新增输入一起计算，整条轨迹比全部复用少用 13.02 ms。要判断一个块值不值得读，需要同时知道它在哪、谁在占用链路、放弃它会多算多少，以及首 token 还剩多少时间。

v1.15.1 在 [Prefix Cache](prefix-cache.md) 上增加可选的 `topology`。传入空对象即可采用默认拓扑。省略它时沿用原有分层队列。以下数值均为纯理论推演，无需运行模型或采集性能数据。

## 1. 从请求树得到可复用块

`Request.parent_id` 指向唯一父请求。子请求的 `prompt` 和 `token_ids` 只描述新增部分。父请求必须提供完整输入 ID 和与输出长度相等的 `generated_ids`，各轮共享同一 `cache_namespace`。令父轮为 p，新增输入为 U，输出序列为 Y，工具等待为 w，实际到达为 a。

$$
X_i=X_p\Vert Y_p\Vert U_i,\qquad a_i=\max(a_i^{input},t_p^{end}+w_i)
$$

工具等待影响整段任务的耗时。子轮 TTFT 从实际到达开始计时，包括排队和回读。多个子轮可以并行，单父树使用 `parent_id`。从 v1.15.2 起，等待多个工具返回可使用 `parent_ids`，见[多分支汇合](agent-dag.md)。

父轮输入长度 L，输出 O，块宽 B。最后一个采样 token 还没有再次输入模型。子轮还需留至少一个位置计算 logits。因此父轮可发布块数和子轮可跳过块数分别受以下上界限制。

$$
N_p=\left\lfloor\frac{L_p+O_p-1}{B}\right\rfloor,\qquad N_i\le\min\left(N_p,\left\lfloor\frac{L_i-1}{B}\right\rfloor\right)
$$

例如 B 为 256，父轮输入 1024、输出 17。工具分支追加 239 得到 1280。父轮只形成 4 个完整块，工具分支至多复用 1024，仍需处理 17+239 个位置。实际还要检查连续路径、淘汰和传输依赖。若输出增加到 257，父轮才会多形成一个完整块。

单池直接发布已完成的块。分离部署下，Prefill（P）向 Decode（D）交付完整提示 KV，包括 P 命中的历史。若 Decode 填满新块且有已知 ID 可索引，按 [KV 重新分片](kv-reshard.md) 计算 D→P 回传，在回传完成前保留源数据。目录中已登记的副本可能仍在写入，读者必须等依赖完成。

## 2. 每条传输经过哪些资源

`CacheTopology` 将 GPU 按实例和卡号顺序放置，每节点默认 8 卡。D 默认从下一完整节点开始，`colocate=true` 允许紧接 P 排布。单池共用相同 GPU。节点内每类链路按双向共享的总预算计，HBM 逐卡计。默认容量单位为十进制 GB/s。

| 操作 | 同时扣减的资源 | 默认带宽 |
| --- | --- | --- |
| GPU ↔ 主存 | GPU HBM、PCIe、DRAM | 卡型决定、64、128 |
| 主存 ↔ SSD | DRAM、PCIe、NVMe | 128、64、7 |
| 同节点 GPU 复制 | 两端 HBM、NVLink | NVLink 450 |
| 跨节点 P→D、D→P 或对端读取 | 两端 HBM、两节点各自的 PCIe 和 RDMA | PCIe 64、RDMA 50 |

拓扑模式下链路速率取自 `topology`，外层旧版 `peer_gbs` 等速率不叠加。PD 还受 `PDConfig.bandwidth_gbs` 总上限约束。缓存每一跳另付 `startup_us`，P→D 保留原有分片启动模型。缓存可并发的 DMA 段由全局 `engines` 限制，默认 2。P→D 单独提交，参与相同带宽仲裁。

一段传输大小 S 字节，资源 r 上每字节的需求为 w，带宽为 C。单段内各资源流水工作，依赖的两段按顺序相加。

$$
T_{leg}^{ms}=\frac{startup_{us}}{1000}+\max_r\frac{S w_r}{10^6 C_r}
$$

示例中单块 171,704,320 字节，PCIe 16、NVMe 7、DRAM 128，启动为零。无争用时 NVMe→DRAM 需 24.529 ms，DRAM→HBM 需 10.732 ms，共 35.261 ms。PCIe 累计承担两倍块大小。相同块若在同机对端 HBM，按 450 GB/s 只需 0.382 ms。链路计数跨端、跨跳会重复记录相同的有效载荷。

## 3. 如何与计算内核共同推进

沿用 [PD 内核仲裁](pd-resources.md)。当前内核的独占耗时为 t，HBM 流量为 M，卡带宽为 H。下式统一用字节和毫秒。令 α 为 `dma_share`，优先使用 PD 的显式设置，否则取拓扑值，默认 0.5。

$$
d=\min(H,M/t),\qquad C_{DMA}=H-\min(d,(1-\alpha)H)
$$

将缓存卸载、回读、主动复制、回传与在途 PD 流组成同一集合。在所有资源约束下按最大最小公平分配流速 x。逐步等量提高未受限流的速率，某资源饱和就固定使用它的流，然后继续分配剩余资源。

$$
\sum_f w_{fr}x_f\le C_r,\qquad v=\min\left(1,\min_{g:d_g>0}\frac{H_g-\sum_f w_{fg}x_f}{d_g}\right)
$$

例如两条流各自都能跑满同一个 16 GB/s PCIe 端口，则各得 8 GB/s。若其中一条还受 7 GB/s NVMe 限制，另一条得到 9 GB/s。内核按实际剩余 HBM 运行，DMA 未用满的份额可以返还。每次只前进到下一个到达、启动完成、传输结束或计算边界，流量扣减 xΔt，内核进度增加 vΔt，再重新仲裁。不能把重叠时间从多个阶段重复扣除。

## 4. 哪些块应重算，哪些应提前读

每个可选位置先查连续前缀。对于每块，比较本地各层和可访问的远端 HBM，等待中的副本也要计入就绪时间。对每个新增等待的块之前以及完整匹配末尾，估算复用 n 块的代价。

$$
F(n)=T_{fetch}(n)+\sum_j T_{planner}(h_j,q_j),\qquad h_0=nB,\quad h_{j+1}=h_j+q_j
$$

回读预测按已提交的 PD 流量、缓存队列、引擎及依赖做快照，串行估算新增块。后缀按单请求调用同一 Planner，沿用 chunk 上限和已知 GDN 状态边界。命中块免去前缀计算，但后续注意力仍要读取历史。预测不预知未来合批或流量，最终耗时由事件回放给出。

| 配置 | 决策 |
| --- | --- |
| `read_policy="reuse"` | 取最长连续匹配，默认策略 |
| `fastest` | 选 F 最小的边界，相等时多复用 |
| `deadline` | 在剩余 TTFT 内取最长可行前缀，无可行选项时选最快 |
| `prefetch_policy="fifo"` | 按提交顺序启动已经就绪的段 |
| `slack` | 先按冷计算估计排序待准入请求，再按下式的最晚启动时刻从小到大派发 DMA |

$$
D_i=a_i+\min(B_i^{TTFT},B_{global}^{TTFT}),\qquad s_i=D_i-F_i(n)
$$

缺省预算视作无穷。请求级字段为 `ttft_budget_ms`。优先级沿依赖传到尚未完成的写回或复制，已启动的段不抢占。s 是优先级依据，允许有空闲引擎时提早启动。开启 `prefetch` 可让其他就绪请求继续计算。超过预算仍继续模拟，最后按实得 TTFT 与最大相邻 token 间隔判定。

`cache_aware` 路由优先比较决策后可用的块数，再比较预计就绪时刻和负载。`replicate_after` 默认关闭，设为正整数后按节点累计被选中的命中次数。达到阈值后，每次命中最多向另一个前缀连续且有空闲 HBM 的位置复制一份。需要 `sharing=true`。主动复制计入已有 HBM 副本，达到 `max_replicas`（默认 2）后不再发起。普通按需填充独立于此限制。冷块先到请求侧再复制，复制不会强制驱逐已有块。

## 5. 复现四请求 Agent 对照

在仓库根目录安装 IFSim 后执行。第一条命令生成完整请求数组和六组 CSV，第二条单独检查开启复制的最快策略。

```bash
python examples/serving/agent_cache.py
ifsim predict examples/models/qwen3.8-27b --device h200 --pd examples/serving/agent-pd.json --prefix-cache examples/serving/agent-cache.json --requests examples/serving/agent-turns.generated.json --batch 3 --prefill-chunk-size 256 --target-ttft-ms 45 --target-tpot-ms 80
```

[工作负载脚本](https://github.com/taishan1994/IFSim/blob/main/examples/serving/agent_cache.py) · [缓存配置](https://github.com/taishan1994/IFSim/blob/main/examples/serving/agent-cache.json) · [PD 配置](https://github.com/taishan1994/IFSim/blob/main/examples/serving/agent-pd.json) · [结果 CSV](https://github.com/taishan1994/IFSim/blob/main/examples/serving/agent-cache.csv)

两台 P 实例各用一张 B200，同节点。D 使用另一节点的一张 H200，batch 为 3。每位置预留 HBM、DRAM 各 384 MiB，NVMe 1 GiB。块和 chunk 均为 256。TTFT 上限 45 ms，每个相邻输出间隔上限 80 ms。

| 请求 | 父轮结束后等待 ms | 展开输入 / 输出 | 可匹配 / 选择 token | TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| plan | 0 | 1024 / 17 | 0 / 0 | 30.25 |
| tool-a | plan + 2 | 1280 / 9 | 1024 / 1024 | 29.39 |
| tool-b | plan + 2 | 1280 / 9 | 1024 / 1024 | 30.83 |
| reply | tool-a + 4 | 1536 / 16 | 1280 / 1024 | 16.13 |

reply 在 407.898 ms 到达。选择四块时，预估回读 0.763 ms，后缀 512 个位置需要 15.355 ms，最晚启动约为 407.898 + 45 − 16.118 = 436.780 ms。后缀中 256 个位置属于主动放弃的匹配块，其余 256 个本来就需要计算。

| 复制阈值 | 策略 | 命中 token | 重算 token | 最大 TTFT ms | 最大间隔 ms | 违约请求 | 有效输出 token/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 关闭 | reuse | 2304 | 0 | 50.77 | 69.24 | 1 | 53.67 |
| 关闭 | fastest | 1024 | 1280 | 45.27 | 69.24 | 1 | 54.96 |
| 关闭 | deadline | 1024 | 1280 | 45.27 | 69.24 | 1 | 54.96 |
| 1 | reuse | 3328 | 0 | 30.83 | 78.09 | 0 | 82.57 |
| 1 | fastest | 3072 | 256 | 30.83 | 78.09 | 0 | 84.35 |
| 1 | deadline | 3328 | 0 | 30.83 | 78.09 | 0 | 82.57 |

开启复制额外搬运 343,408,640 字节。最快组合的有效输出为 51 / 0.604644 ≈ 84.35 token/s。关闭复制的最快策略虽然只超时约 0.27 ms，整条 reply 的 16 个输出都不计入有效吞吐，得到 35 / 0.636844 ≈ 54.96 token/s。这里复制降低了 TTFT，同时拉长了最大输出间隔。若将间隔上限改到 75 ms，应重新排序。

## 6. Planner 输出与适用范围

- `predict`、`analyze` 传入 `prefix_cache=PrefixCacheConfig(topology=CacheTopology(), ...)`，也可直接用 JSON 嵌套对象。[搜索](search.md) 使用 `cache_configs` 或 `--cache-configs` 传入候选数组。上表保留未达标组合，便于解释差异。
- `requests[].cache_decision` 记录可匹配量、放弃量、预计回读和后缀耗时、剩余预算及最晚启动时刻。默认最长匹配加 FIFO 可跳过后缀预测。
- `metrics.prefix_cache` 提供逐资源 `link_bytes`、`peak_engines`、`replica_bytes`、`return_bytes`、`decoded_blocks`、`pd_overlap_ms` 和 `kernel_overlap_ms`。最后一个请求结束后仍统计后台搬运，额外时间为 `drain_ms`，不加到用户响应时间。
- 打开 `trace` 可按 `fabric` 检查每段速率和 HBM 样本，按 `cache_offload`、`cache_reload`、`cache_peer`、`cache_replica`、`cache_return` 检查提交、启动和完成时间。

模型采用节点聚合带宽、平均内核需求和整块依赖。没有展开 PCIe 交换机树、NUMA 差异、协议重传及主机中转缓冲区容量。热点由历史命中计数定义，输入 ID 和工具等待时间由工作负载给定。局部预测不能保证 TTFT 达标，示例最优值只适用于所列候选与当前轨迹。
