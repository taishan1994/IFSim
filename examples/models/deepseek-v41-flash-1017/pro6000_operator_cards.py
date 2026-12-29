"""Generate standalone SVG operator diagrams and their ledger index."""
import json
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parent
DOC = ROOT.parents[2] / "docs"
ASSETS = DOC / "assets" / "v41-ops"

# Each column waits for the preceding column. | separates independent lanes.
OPS = [
("embedding","Embedding · 复制式查表","embedding",
"Token ID;行地址;本卡词表读取;隐藏状态",
"B = UHw + T(i + Ho)     t = B / BW显存",
"U 默认等于 T。简化模式 i、o 都为 0，详细模式索引 4 B、输出每元素 2 B。四卡各自查表，无归约。"),
("norm","残差相加与 RMSNorm","add_norm",
"主分支|残差;逐元素相加;平方均值与 rsqrt;缩放输出",
"简化 B = 6TH     详细 F = 5TH + T，B = 8TH     t = R",
"详细模式保留残差，并计 T 次倒平方根。融合后按一个内核计时，不能再加各中间步骤的读写。"),
("query","Query · 低秩投影","q_down q_up",
"隐藏状态 H;Q-down 至 1280;Q-up 至 hD;本卡查询向量",
"t = G(T,H,1280) + G(T,1280,hD)",
"Q-up 等待 Q-down，后者的结果也送给索引查询。KV-down 可以独立准备。"),
("kv","滑窗 KV · 单头投影","kv_down",
"隐藏状态 H;投影至 D;归一化与旋转;本层滑窗 KV",
"F = 2THD     t = G(T,H,D)",
"每层一个共享 KV 头。RoPE 占 D 内的 64 维，归一化和旋转在图中标出逻辑位置，未单独计时。"),
("index","DSA · 压缩与索引评分","compress_kv compress_gate compress_pool index_query index_key index_weight v41_score",
"源层输入;压缩 KV 与索引 K|索引 Q 与头权重;逐头打分;本卡头加权",
"F评分 = 2 I Di Σ floor(n/c)     t = Σ G投影 + R池化 + R评分",
"KV 源层产生压缩行，c=2 时增加门控池化。索引源层更新查询与权重，I 为每卡 8 个索引头。"),
("select","DSA · 跨卡归约与位置选择","index_reduce.intra candidate_blocks v41_topk",
"本卡得分;TP4 分数归约;候选块筛选;共享 Top-512",
"N = Σ floor(n/c)     B通信 = 1.5 × 4N     B选择 = 4N + 8Σk",
"仅 8 个索引源层打分。第 20 层发布候选块，k=min(512, floor(n/c))，后续非源层复用位置。"),
("store","KV Cache · 分库写回","cache_store",
"当前 Token;本层滑窗行|源层压缩行|源层索引键;分库写回;后续查询读取",
"B = 512T + (512 + 68) × 新增源行数     t = B / BW显存",
"本部署两个 KV 库按 FP8，索引键用 FP4 加 4 个分组尺度。只有源层写共享库。"),
("prefill","Prefill · 双路稀疏注意力","v41_prefill",
"本卡 Q|滑窗与压缩 KV|共享位置 ID;稀疏 QK;统一 Softmax;聚合共享 V",
"F = 4hDP     t = R双路核心",
"P 为所有请求的滑窗与压缩位置对之和。两路在同一 Softmax 中归一化。投机验证也可调用此路径。"),
("decode","Decode · 共享 KV 检索","v41_decode",
"当前查询;最近 128 行|至多 512 个压缩行;分片内注意力;局部统计量",
"F = 4hDP     t = R单步核心",
"第 0、1 层没有压缩分支。其余层对长上下文最多访问 640 行，合并另计。"),
("split","Split-KV · 在线归一化合并","split_kv_reduce",
"分片统计量;求全局最大值;重标分子|重标分母;归一化",
"B临时 = 4ThS(D + 2)     t = R合并",
"S 受 KV 分块数限制，上限 4。单分片时直接输出，不再执行旧 MLA 的 expand_v。"),
("out","Attention · 分组低秩输出","out_group out",
"16 个本地头;分组投影 A|分组投影 B;拼接为 2048;投影至隐藏态",
"F = 2T × (2 × 4096 × 1024 + 2048H)",
"共 8 组，每卡 2 组。每组 8 个头，组内独立投影至 1024，拼接后执行行并行投影。"),
("attn-ar","Attention · TP4 All-Reduce","attention_reduce.intra",
"四卡局部和;Reduce-Scatter;All-Gather;残差与归一化",
"X = 2TH     t = 2 × (3/4) X / (64 GB/s)",
"通信等待输出投影。最后一格是下游消费者，归一化时间另计。"),
("router","Router · 专家打分","router",
"归一化隐藏态;路由矩阵乘;384 个分数;送入专家筛选",
"F = 2TH × 384     t = G(T,H,384)",
"路由打分和共享专家可独立开始。账本分别记录两者，未假设完全重叠。"),
("topk","Router · Top-6 专家选择","route_topk",
"384 个分数;扫描候选;保留 6 项;专家 ID 与权重",
"B = T[384 × 2 + 6 × (2 + 4)]     t = B / BW显存",
"默认 route_topk 按访存计。此处选专家，DSA Top-K 选历史位置。"),
("dispatch","Dispatch · 分发与重排","dispatch expert_permute",
"Token 与专家 ID;展开为 6T 行;按专家重排;分组输入",
"J = 6T     B重排 = J(4H + 4)     t = R重排 + t跨卡",
"EP=1 时跨卡分发为零，每行仍需读写 BF16 向量和处理 4 字节偏移。"),
("expert","Grouped MoE · 路由专家","expert_gate_up expert_silu_mul expert_down",
"各专家有效行;Gate 投影|Up 投影;SiLU(Gate) × Up;Down 投影",
"F矩阵 = 6JHf     t = G(J,H,2f) + R激活 + G(J,f,H)",
"Gate 和 Up 合成一次分组矩阵乘。按活跃专家读取 NVFP4 权重，每个专家的尾块独立填充。"),
("combine","Combine · 还原与加权","expert_unpermute combine weighted_sum",
"专家结果;逆重排;乘路由权重;按原 Token 求和",
"B逆排 = J(4H + 4)     F加权 = 11TH     t = R逆排 + R加权",
"EP=1 无跨卡回传。每个元素做 6 次乘法和 5 次加法，加权读写为 2T(7H + 6) 字节。"),
("shared","共享专家 · SwiGLU 与汇合","gate_up silu_mul down shared_add",
"隐藏状态;Gate 与 Up;SiLU 乘积及 Down|路由专家结果;两路相加",
"t共享及汇合 = G(T,H,2s) + R激活 + G(T,s,H) + R加法",
"路由结果为外部输入，耗时另计。共享专家处理 T 行，不复制成 6T 行。"),
("ffn-ar","FFN · TP4 All-Reduce","ffn_reduce.intra",
"本卡专家汇合;Reduce-Scatter;All-Gather;交给后续层",
"X = 2TH     t = 1.5X / (64 GB/s)",
"与注意力归约分属两个同步点。T=8192 时每次每卡传输 125829120 字节，理论耗时 1.96608 ms。"),
("dma","Engram · CPU 查表与预取","engram_prefetch",
"历史 Token;CPU 常驻表;PCIe 预取|可重叠计算;等待数据就绪",
"B单层 = 24T(256 + 8)     t可见 = 0.2B单层 / (64 GB/s)",
"仅在层 1 和 14 入口计费。80% 重叠为理论假设，CPU 查表延迟未单独计算。"),
("engram","Engram · 批量投影与门控","engram engram_gate",
"全批次查表行;共享投影矩阵;拆分 Key 与 Value;门控更新残差",
"F投影 = 2T × 6144 × 25600     t = R投影 + R门控",
"每个启用层每次批量调用读取一次投影矩阵，查表、激活和门控工作量随 T 增长。"),
("final","Final RMSNorm · 输出归一化","",
"最终隐藏态;平方均值;加 ε 后求 rsqrt;缩放与输出",
"F = 4TH + T     B = 4TH     t独立 = R标量",
"这是独立 RMSNorm 的理论式。当前示例没有 final_norm 单列，不能直接再加一次。"),
("head","LM Head · 词表投影","lm_head",
"选取输出行;本卡词表投影;局部 Logits;可选 All-Gather",
"V本卡 = 32320     t = G(M,H,32320) + t可选收集",
"M 只计需要 logits 的行。本例关闭 gather。输入 Embedding 复制与输出词表分片可同时成立。"),
("sampling","Sampling · 生成输出","",
"目标分数;按策略选词;提交有效 Token;更新请求状态",
"t独立 = Σ R采样内核     本例无单列采样时间",
"此图表示逻辑输出。首 Token 可由最后一段 Prefill 产生，不固定追加一轮 Decode。"),
("quant","激活量化 · FP8 与 NVFP4","",
"BF16 激活;求绝对最大值;计算缩放因子;缩放与打包",
"A₈ = 4MK     A₄ = 4MK + M ceil(K/2) + 2M ceil(K/16)",
"融合时转换量 A 进入 GEMM 的标量资源项。独立模式另计 R转换，读 2MK 字节，写打包数据及尺度。"),
("dequant","权重反量化 · 非原生路径","",
"压缩权重|缩放因子;解包与转换;恢复 BF16;送入矩阵乘",
"B独立 = B压缩及元数据 + 2KN     t独立 = R转换 + G矩阵",
"上式按一份权重。原生 NVFP4 块缩放无需先写回完整 BF16 矩阵，本例不另加展开时间。"),
("dspark","DSpark · 投机验证","",
"当前上下文;草拟至多 3 项;目标模型验证;提交并更新 KV",
"ΔO = min(剩余量, 1 + 接受前缀长度)     t轮 = 轮末 − 轮首",
"按单路径草拟加纠正或奖励 Token 示意。未接受项不进输出计数，实际每轮耗时取调度事件。"),
]

def render(i, op):
    slug, title, keys, flow, formula, note = op
    ink = "#142d43"
    color = ("#185998" if i <= 11 else "#a34b17" if i in (12,19) else
             "#067465" if i <= 18 else "#744495")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="286" viewBox="0 0 960 286" role="img"><title>{escape(title)}</title><desc>{escape(note)}</desc>',
             '<rect width="960" height="286" rx="14" fill="#f6f9fc"/>']

    def label(x, y, text, size=17, fill=ink, weight=500, anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" font-weight="{weight}" font-family="Segoe UI,Microsoft YaHei,sans-serif">{escape(text)}</text>')

    label(24, 38, f"{i:02}   {title}", 22, color, 700, "start")
    label(934, 37, "IFSim    /    V4.1 FLASH    ·    TP4", 15, ink, 600, "end")
    columns = [stage.split("|") for stage in flow.split(";")]
    assert len(columns) == 4
    for j, col in enumerate(columns):
        x = 24 + j*238
        for k, name in enumerate(col):
            y = 127 + (k-(len(col)-1)/2)*44
            h = 56 if len(col)==1 else 36
            parts.append(f'<rect x="{x}" y="{y-h/2}" width="198" height="{h}" rx="7" fill="white" stroke="{color}" stroke-width="1.4"/>')
            label(x+99,y+6,name,17,color,600)
            if j:
                parts.append(f'<path d="M{x-20} 127 V{y} H{x-8}" fill="none" stroke="{ink}" stroke-width="1.6"/><path d="M{x-9} {y-5}l8 5 -8 5Z" fill="{ink}"/>')
            if j<3:
                parts.append(f'<path d="M{x+198} {y} H{x+218} V127" fill="none" stroke="{ink}" stroke-width="1.6"/>')
    parts.append(f'<rect x="24" y="206" width="912" height="60" rx="8" fill="{ink}"/>')
    label(480,243,formula,19,"white",600)
    return "\n".join(parts+["</svg>"])


def main():
    data = json.loads((ROOT/"pro6000-p0-operators.json").read_text(encoding="utf8"))
    ledgers = (data["ttft_input_c1"]["prefill_ms"], data["tpot_output_c10"]["decode_ms"])
    ASSETS.mkdir(exist_ok=True)
    lines = []
    seen = set()
    for i, op in enumerate(OPS,1):
        slug,title,keys,_,_,note = op
        path = ASSETS / (slug+".svg")
        path.write_text(render(i,op), encoding="utf8")
        url = path.relative_to(DOC).as_posix()
        lines.extend([f"### {i:02}　{title}", "", f"[![{title}]({url})]({url})", "", note, ""])
        if keys:
            names = keys.split()
            assert not seen.intersection(names)
            seen.update(names)
            a,b = [sum(d.get(k,0) for k in names) for d in ledgers]
            lines.extend([f"静态累计 · Prefill **{a:.6f} ms**　｜　Decode **{b:.6f} ms**", "",
                          "对应字段 " + "、".join(f"`{k}`" for k in names), ""])
    for d in ledgers:
        assert all(k in seen for k,v in d.items() if v)
        print(sum(d.values()))
    page = DOC/"deepseek-v41-cost-model.md"
    start,end = "<!-- operator-cards -->","<!-- /operator-cards -->"
    before,rest = page.read_text(encoding="utf8").split(start)
    after = rest.split(end)[1]
    page.write_text(before+start+"\n\n"+"\n".join(lines)+"\n"+end+after,encoding="utf8")


if __name__ == "__main__":
    main()
