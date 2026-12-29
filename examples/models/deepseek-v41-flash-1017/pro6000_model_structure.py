"""Draw a clean paper-style DeepSeek-V4.1-Flash structure diagram."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deepseek-v41-flash-model-structure.png"
DOC_OUT = ROOT.parents[2] / "docs" / "assets" / OUT.name
DOC_OUT.parent.mkdir(parents=True, exist_ok=True)

C = {"blue":"#DCEAF5", "blue2":"#BFD9EC", "green":"#D8EBCF", "yellow":"#F7E7AE", "red":"#F1C6C6", "gray":"#F2F3F4", "ink":"#27313A", "muted":"#64717B", "redink":"#9B4E4E"}
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.5})

def node(ax, x, y, w, h, label, face, fs=8.2, bold=False, edge=C["ink"]):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.008,rounding_size=0.012",facecolor=face,edgecolor=edge,linewidth=.8))
    ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=fs,weight="bold" if bold else "normal",color=C["ink"],linespacing=1.18)
    return (x,y,w,h)

def txt(ax, x, y, s, **kw):
    defaults=dict(ha="center",va="center",color=C["muted"])
    defaults.update(kw); ax.text(x,y,s,**defaults)

def ar(ax, x1,y1,x2,y2, color=C["ink"], lw=1.0, ls="-", rad=0.0, ms=10):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=ms,linewidth=lw,linestyle=ls,color=color,connectionstyle=f"arc3,rad={rad}"))

def right(n): return (n[0]+n[2], n[1]+n[3]/2)
def left(n): return (n[0], n[1]+n[3]/2)
def top(n): return (n[0]+n[2]/2,n[1]+n[3])
def bottom(n): return (n[0]+n[2]/2,n[1])

def main():
    fig=plt.figure(figsize=(14,9),dpi=220,facecolor="white")
    gs=fig.add_gridspec(2,1,height_ratios=[.66,1.34],hspace=.22)
    topax=fig.add_subplot(gs[0]); ax=fig.add_subplot(gs[1])
    for a in (topax,ax): a.axis("off"); a.set_xlim(0,1); a.set_ylim(0,1)
    fig.suptitle("DeepSeek-V4.1-Flash",fontsize=16,weight="bold",color=C["ink"],y=.985)
    txt(topax,.5,.91,"END-TO-END INFERENCE PATH",fontsize=10.5,weight="bold",color=C["ink"])
    labels=[("Input\ntokens","prompt 8192"),("Embedding\nreplicated" ,"no TP"),("40 × Transformer\nblocks","TP4"),("Final\nRMSNorm","BF16 residual"),("LM Head","vocab projection"),("Logits","sampling / output")]
    xs=[.025,.19,.355,.52,.685,.85]; ns=[]
    for x,(a,b) in zip(xs,labels):
        n=node(topax,x,.43,.125,.22,a,C["blue"] if a not in ("40 × Transformer\nblocks",) else C["blue2"],fs=9,bold=True)
        ns.append(n); txt(topax,x+.0625,.385,b,fontsize=7.2)
    for a,b in zip(ns,ns[1:]): ar(topax,*right(a),*left(b),lw=1.15)
    txt(topax,.5,.16,"FP8 main weights · FP8 KV cache · FP4 routed experts · BF16 residual path",fontsize=8)
    txt(topax,.5,.075,"Engram is active at layers 1 and 14 and is prefetched from CPU RAM into GPU staging memory",fontsize=7.7,color=C["redink"])

    txt(ax,.5,.965,"ONE TRANSFORMER BLOCK  ·  repeated 40 times",fontsize=10.5,weight="bold",color=C["ink"])
    txt(ax,.5,.925,"The diagram separates the critical path from parallel candidate work and the Engram side path",fontsize=7.7)

    # Main horizontal stages
    norm=node(ax,.025,.53,.105,.18,"Residual\nRMSNorm",C["blue"],fs=8.5,bold=True)
    attn=node(ax,.17,.48,.20,.28,"",C["blue2"],fs=10,bold=True)
    ax.text(.27,.735,"MLA / DSA",ha="center",va="center",fontsize=10,weight="bold",color=C["ink"])
    ax.text(.27,.705,"sparse attention",ha="center",va="center",fontsize=8.2,color=C["ink"])
    # attention internals, intentionally no crossing arrows
    q=node(ax,.185,.595,.17,.065,"Q/KV projections",C["gray"],fs=7.2)
    idx=node(ax,.185,.505,.17,.065,"DSA indexer + top-k",C["gray"],fs=7.2)
    ar(ax,*bottom(q),*top(attn),lw=.75,color=C["muted"])
    ar(ax,*bottom(idx),*bottom(attn),lw=.75,color=C["muted"])
    attnred=node(ax,.405,.53,.105,.18,"TP4\nAttention\nReduce",C["yellow"],fs=7.7,bold=True)

    moe=node(ax,.555,.43,.205,.38,"",C["green"])
    ax.text(.6575,.785,"Grouped MoE",ha="center",va="center",fontsize=9.3,weight="bold",color=C["ink"])
    router=node(ax,.575,.67,.165,.09,"Router · Top-6 / 384",C["gray"],fs=7.5)
    dispatch=node(ax,.575,.54,.078,.08,"Dispatch",C["gray"],fs=7.3)
    experts=node(ax,.662,.54,.078,.08,"FP4\nexperts",C["gray"],fs=7.3)
    combine=node(ax,.575,.45,.165,.06,"Combine",C["gray"],fs=7.3)
    ar(ax,*top(router),*top(dispatch),lw=.7,color=C["muted"])
    ar(ax,*top(router),*top(experts),lw=.7,color=C["muted"])
    ar(ax,*bottom(dispatch),*top(combine),lw=.7,color=C["muted"])
    ar(ax,*bottom(experts),*top(combine),lw=.7,color=C["muted"])
    ff_red=node(ax,.775,.53,.10,.18,"TP4\nFFN\nReduce",C["yellow"],fs=7.7,bold=True)
    out=node(ax,.90,.53,.075,.18,"Residual\noutput",C["blue"],fs=7.1,bold=True)
    ar(ax,*right(norm),*left(attn),lw=1.15)
    ar(ax,*right(attn),*left(attnred),lw=1.15)
    ar(ax,*right(attnred),*left(router),lw=1.15)
    ar(ax,*right(moe),*left(ff_red),lw=1.15)
    ar(ax,*right(ff_red),*left(out),lw=1.15)

    # Engram side lane with a single clear route
    ax.add_patch(Rectangle((.12,.105),.72,.19,facecolor="#FFF8F8",edgecolor="#D59B9B",linewidth=.8,linestyle="--"))
    txt(ax,.48,.275,"ENGRAM SIDE PATH  ·  layers 1 and 14 only",fontsize=8.2,weight="bold",color=C["redink"])
    e1=node(ax,.16,.145,.16,.085,"CPU RAM\nlookup",C["red"],fs=7.5,bold=True,edge=C["redink"])
    e2=node(ax,.38,.145,.16,.085,"DMA prefetch\n64 GB/s",C["red"],fs=7.5,bold=True,edge=C["redink"])
    e3=node(ax,.60,.145,.19,.085,"GPU staging +\nprojection",C["red"],fs=7.5,bold=True,edge=C["redink"])
    ar(ax,*right(e1),*left(e2),color=C["redink"],lw=1.0)
    ar(ax,*right(e2),*left(e3),color=C["redink"],lw=1.0)
    ar(ax,*top(e3),.79,.53,color=C["redink"],lw=.9,ls="--",rad=-.12)
    txt(ax,.48,.075,"80% prefetch overlap; visible DMA tail remains on the layer critical path",fontsize=7.4,color=C["redink"])

    # legend
    ax.add_patch(Rectangle((.025,.11),.07,.16,facecolor="white",edgecolor="#D0D5D8",linewidth=.7))
    txt(ax,.06,.245,"Legend",fontsize=7.5,weight="bold",color=C["ink"])
    for y,c,s in [(.215,C["blue2"],"attention"),(.18,C["green"],"MoE"),(.145,C["yellow"],"TP reduce"),(.115,C["red"],"Engram")]:
        ax.add_patch(Rectangle((.035,y-.01),.012,.012,facecolor=c,edgecolor="none")); ax.text(.052,y,s,ha="left",va="center",fontsize=6.8,color=C["muted"])
    fig.savefig(OUT,dpi=300,bbox_inches="tight",facecolor="white")
    fig.savefig(DOC_OUT,dpi=300,bbox_inches="tight",facecolor="white")
    print(OUT)

if __name__ == "__main__": main()
