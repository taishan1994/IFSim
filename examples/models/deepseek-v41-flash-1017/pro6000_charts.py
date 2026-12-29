"""Regenerate the chapter's figures and numerical tables from checked-in results."""
from collections import Counter
import json
import math

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pro6000_attribution import DATA, ROOT, grid

DOC = ROOT.parents[2]/"docs"
OUT = DOC/"assets"/"v41-bottleneck"
OUT.mkdir(exist_ok=True, parents=True)
D = json.loads(DATA.read_text())
blue, green, red, ink = "#315B9C", "#007E76", "#C54A22", "#192F47"
mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"], "font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.edgecolor":"#BDC9D7","axes.labelcolor":ink,"text.color":ink,
                     "xtick.color":ink,"ytick.color":ink, "axes.titlepad":14,
                     "axes.titleweight":"bold","axes.titlesize":13,"axes.axisbelow":True,
                     "axes.unicode_minus":False,"grid.color":"#E6ECF2","ytick.major.size":0})


def save(fig, name):
    fig.savefig(OUT/f"{name}.png",dpi=180, bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def groups(d):
    totals = Counter()
    for op,v in d["ops"].items():
        if op.endswith(".intra"):
            key = "TP 三类归约"
        elif op in ("expert_gate_up","expert_down"):
            key = "路由专家 GEMM"
        elif op.startswith("expert_") or op=="weighted_sum":
            key = "重排、激活与加权"
        elif op.startswith("v41") or op.startswith("split_kv"):
            key = "注意力核心与评分"
        elif op.startswith("engram"):
            key = "Engram"
        elif op=="draft":
            key = "Draft"
        else:
            key = "其余算子"
        totals[key] += v["wall"]/d["sensitivity"]["base"]["elapsed_ms"]
    assert math.isclose(sum(totals.values()),1)
    return totals


def bars(ax, labels, values, title, limit):
    ax.set_title(title, loc="left")
    ax.barh(labels,values,height=.56,color=[red if x<0 else blue if j==0 else green
                                           for j,x in enumerate(values)])
    ax.invert_yaxis()
    ax.set_xlim(min(0,min(values)*1.8),limit)
    ax.axvline(0,color=ink,lw=.7)
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    for i,x in enumerate(values):
        ax.text(max(x,0)+.015*limit,i,f"{x:.2%}",va="center",fontsize=10)


def compare():
    for sensitivity in (False,True):
        fig,axes = plt.subplots(1,2,figsize=(11.4,3.7),layout="constrained")
        for ax,(c,d) in zip(axes,D.items()):
            title = "C = 5    输入 8192 → 输出 1" if c=="5" else "C = 25    输入 8192 → 输出 1024"
            if sensitivity:
                labels = ["显存带宽 +25%","PCIe +25%","矩阵算力 +25%","接受率 +10 pp","关闭预取重叠"]
                s = d["sensitivity"]
                vals = [s[m]["tps"]/s["base"]["tps"]-1 for m in ("memory","pcie","tensor","accept","no_prefetch")]
                bars(ax,labels,vals,title,max(.25,1.35*max(vals)))
            else:
                g = groups(d)
                labels = ["路由专家 GEMM","TP 三类归约","重排、激活与加权","注意力核心与评分","Engram","Draft","其余算子"]
                bars(ax,labels,[g[k] for k in labels],title,.83)
        save(fig,"sensitivity" if sensitivity else "wall")


def sweep():
    short,long = grid()
    fig,axes = plt.subplots(3,1,figsize=(10,7.8),layout="constrained")
    for ax,rows,key,title,threshold in zip(axes,[short,long,long],["ttft_ms","output_tps","tpot_ms"],
            ["输出 1   ·   平均 TTFT（ms）","输出 1024   ·   输出吞吐（token/s）","输出 1024   ·   平均 TPOT（ms）"],
            [2000,None,30]):
        xs = [r["concurrency"] for r in rows]
        ys = [r[key] for r in rows]
        if threshold:
            ax.axhline(threshold,ls="--",color=red,lw=1.5)
        if rows is long:
            ax.axvspan(17.5,27.5,color="#EDF4FA")
        ax.grid(axis="y")
        ax.plot(xs,ys,"o-",ms=4,color=blue)
        ax.set_title(title,loc="left")
        ax.set_xticks([1,5,10,15,17,19] if rows is short else [1,5,10,15,17,20,23,25,27])
        ax.set_xlim(.5,len(xs)+.5)
        for x,y,r in zip(xs,ys,rows):
            if not r["meets_slo"]:
                ax.scatter(x,y,color=red,zorder=3,s=22)
            if x==(5 if rows is short else 25):
                ax.scatter(x,y,color=green,s=75,zorder=4)
                ax.annotate(f"C={x}    {y:.2f}",(x,y),xytext=(24,28) if x==5 else (-126,-36),
                            textcoords="offset points",arrowprops=dict(arrowstyle="->",color=green),
                            color=green,bbox=dict(facecolor="white",edgecolor="none",pad=2))
    axes[-1].set_xlabel("并发请求数 C")
    save(fig,"sweep")


def table(c,d):
    w = d["work"]
    rows = ["| 算子 | 累计 s | 占比 | TTFT 窗口 ms | TPOT ms | TFLOP | 显存 GB | FLOP/B | 主限 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k,v in sorted(d["ops"].items(),key=lambda i:-i[1]["wall"]):
        f = w.get(k+".flops",0)
        b = w.get(k+".traffic_bytes",0) if k!="engram_prefetch" else 0
        limits = {n.split(".bound_")[1][:-3]:x for n,x in w.items() if n.startswith(k+".bound_")}
        bound = max(limits,key=limits.get) if limits and b else ("Draft" if k=="draft" else "PCIe")
        pct = v["wall"]/d["sensitivity"]["base"]["elapsed_ms"]
        local = f"{f/1e12:.3f} | {b/1e9:.3f} | {f/b:.2f}" if b else "— | — | —"
        tp = f"{v.get('tpot',0):.5f}" if c=="25" else "—"
        rows.append(f"| `{k}` | {v['wall']/1000:.5f} | {pct:.3%} | {v.get('queue',0)+v.get('first',0):.4f} | {tp} | {local} | {bound} |")
    return "\n".join(rows)


def update():
    p = DOC/"deepseek-v41-bottleneck.md"
    text = p.read_text(encoding="utf8")
    inserts = {c:table(c,d) for c,d in D.items()}
    lines = ["| 单变量 | C=5 输入/s | TTFT ms | 收益 | C=25 输出/s | TPOT ms | 收益 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for m,label in zip(("base","memory","pcie","tensor","accept","no_prefetch"),
                       ("基线","显存带宽 +25%","PCIe +25%","矩阵峰值 +25%","接受率各 +10 个百分点","预取隐藏降至 0")):
        line = f"| {label} |"
        for c,k in (("5","ttft_ms"),("25","tpot_ms")):
            s = D[c]["sensitivity"]
            r = s[m]
            line += f" {r['tps']:.2f} | {r[k]:.3f} | {r['tps']/s['base']['tps']-1:+.2%} |"
        lines.append(line)
    inserts["delta"] = "\n".join(lines)
    for name,body in inserts.items():
        start,end = f"<!-- {name} -->",f"<!-- /{name} -->"
        text = text.split(start)[0]+start+"\n\n"+body+"\n\n"+end+text.split(end)[1]
    p.write_text(text,encoding="utf8")


def windows():
    fig,ax = plt.subplots(figsize=(10,3.2),layout="constrained")
    for i,(c,key) in enumerate([("5","ttft"),("25","ttft"),("25","tpot")]):
        phases = D[c]["phases"].values()
        if key=="ttft":
            vals = [sum(x.get(k,0) for x in phases) for k in ("queue","first")]
            labels = ["等首次调度","至首词"]
        else:
            vals = [D[c]["phases"][k]["tpot"] for k in ("generation","mixed","draft")]
            labels = ["纯生成轮","混合轮","Draft"]
        pos = 0
        for name,x,color in zip(labels,vals,[blue,green,red]):
            width = x/sum(vals)
            ax.barh(i,width,left=pos,color=color,height=.63)
            if width>.05:
                ax.text(pos+width/2,i,f"{name}  {x:.2f}",ha="center",va="center",color="white",fontsize=10)
            else:
                ax.text(1.02,i,f"{name}  {x:.3f}",va="center",color=red,fontsize=10)
            pos += width
    ax.set_yticks(range(3),["C=5   TTFT","C=25   TTFT","C=25   TPOT"])
    ax.invert_yaxis()
    ax.set_xlim(0,1.2)
    ax.set_xticks([0,.25,.50,.75,1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("请求时间分解    /    各行独立归一化，标注为毫秒",loc="left")
    save(fig,"windows")


if __name__=="__main__":
    windows()
    compare()
    sweep()
    update()
