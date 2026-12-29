"""Draw the complete operator-to-metrics dependency graph for DeepSeek-V4.1-Flash."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"deepseek-v41-cost-dependency.png"
DOC=ROOT.parents[2]/"docs"/"assets"/OUT.name
DOC.parent.mkdir(parents=True,exist_ok=True)
C={"ink":"#26333D","muted":"#62717D","blue":"#DCEAF5","blue2":"#BFD9EC","green":"#D9ECCF","yellow":"#F7E7AE","red":"#F2C6C6","purple":"#E1D5F2","white":"#FFFFFF","redink":"#994C4C"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.4})

def box(ax,x,y,w,h,text,face,fs=7.2,bold=False,edge=C["ink"]):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.006,rounding_size=.008",facecolor=face,edgecolor=edge,linewidth=.75))
 ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,weight="bold" if bold else "normal",color=C["ink"],linespacing=1.08)
 return (x,y,w,h)
def r(n): return n[0]+n[2],n[1]+n[3]/2
def l(n): return n[0],n[1]+n[3]/2
def t(n): return n[0]+n[2]/2,n[1]+n[3]
def b(n): return n[0]+n[2]/2,n[1]
def ar(ax,a,b_,color=C["ink"],ls="-",lw=.9,rad=0): ax.add_patch(FancyArrowPatch(a,b_,arrowstyle="-|>",mutation_scale=8,linewidth=lw,linestyle=ls,color=color,connectionstyle=f"arc3,rad={rad}"))
def label(ax,x,y,s,**kw):
 q=dict(ha="center",va="center",color=C["muted"]);q.update(kw);ax.text(x,y,s,**q)

def main():
 fig=plt.figure(figsize=(16,11),dpi=220,facecolor="white")
 ax=fig.add_axes([0,0,1,1]); ax.axis("off"); ax.set_xlim(0,1); ax.set_ylim(0,1)
 ax.text(.5,.983,"DeepSeek-V4.1-Flash · operator dependency and end-to-end timing",ha="center",va="top",fontsize=14,weight="bold",color=C["ink"])
 # section backgrounds
 ax.add_patch(Rectangle((.025,.56),.95,.34,facecolor="#FAFCFD",edgecolor="#D5DEE4",linewidth=.8))
 ax.add_patch(Rectangle((.025,.25),.95,.24,facecolor="#FCFBF8",edgecolor="#E4DED0",linewidth=.8))
 ax.add_patch(Rectangle((.025,.045),.95,.16,facecolor="#FBF8FC",edgecolor="#DDD3E8",linewidth=.8))
 label(ax,.06,.885,"A  ·  MODEL PATH",ha="left",fontsize=9,weight="bold",color=C["ink"])
 label(ax,.06,.475,"B  ·  ONE TRANSFORMER LAYER",ha="left",fontsize=9,weight="bold",color=C["ink"])
 label(ax,.06,.19,"C  ·  EVENT SCHEDULER AND METRIC AGGREGATION",ha="left",fontsize=9,weight="bold",color=C["ink"])
 # Model path
 xs = [.055,.17,.285,.405,.525,.645,.765,.885]
 labs=[("Input\nT tokens",C["blue"]),("Embedding\nreplicated",C["blue"]),("40 × Layer\nloop",C["blue2"]),("Final\nRMSNorm",C["blue"]),("LM Head\nGEMM",C["blue"]),("Logits\ngather",C["blue"]),("Sampling\nnext token",C["purple"]),("Output\ntokens",C["purple"])]
 ns=[]
 for x,(s,c) in zip(xs,labs): ns.append(box(ax,x,.765,.085,.075,s,c,fs=7.3,bold=True))
 for a_,b_ in zip(ns,ns[1:]): ar(ax,r(a_),l(b_),lw=1.0)
 label(ax,.11,.735,"B_lookup/BW",fontsize=6.2);label(ax,.345,.735,"40 × T_layer",fontsize=6.2);label(ax,.57,.735,"GEMM max(F/P,B/BW)",fontsize=6.2);label(ax,.80,.735,"sample cost",fontsize=6.2)
 # layer DAG
 norm=box(ax,.055,.35,.09,.07,"Add +\nRMSNorm",C["blue"],fs=7.0,bold=True)
 q=box(ax,.18,.405,.105,.06,"Q/KV\nprojections",C["blue2"],fs=6.9)
 dsa=box(ax,.18,.315,.105,.06,"DSA indexer\n+ Top-K",C["blue2"],fs=6.9)
 mla=box(ax,.34,.35,.10,.07,"MLA\nsparse attn",C["blue2"],fs=7.2,bold=True)
 ared=box(ax,.48,.35,.09,.07,"TP4\nAttn Reduce",C["yellow"],fs=6.8,bold=True)
 router=box(ax,.61,.405,.09,.06,"Router\nTop-K",C["green"],fs=6.9)
 dispatch=box(ax,.73,.405,.09,.06,"Dispatch\nAll-to-All",C["green"],fs=6.9)
 experts=box(ax,.73,.315,.09,.06,"Grouped MoE\nFP4 GEMM",C["green"],fs=6.9,bold=True)
 combine=box(ax,.84,.35,.09,.07,"Combine\n+ weighted sum",C["green"],fs=6.8)
 fred=box(ax,.95,.35,.0,.07,"",C["yellow"])
 # use visible FFN reduce before edge
 ff=box(ax,.93,.35,.045,.07,"FFN\nReduce",C["yellow"],fs=6.3,bold=True)
 for a_,b_ in [(norm,q),(norm,dsa),(q,mla),(dsa,mla),(mla,ared),(ared,router),(router,dispatch),(dispatch,experts),(experts,combine),(combine,ff)]: ar(ax,r(a_),l(b_),lw=.85)
 label(ax,.23,.285,"parallel",fontsize=6.2,color=C["muted"])
 label(ax,.64,.285,"routing → expert compute",fontsize=6.2,color=C["muted"])
 # engram side path
 eng1=box(ax,.30,.225,.105,.05,"CPU RAM lookup",C["red"],fs=6.7,bold=True,edge=C["redink"])
 eng2=box(ax,.47,.225,.105,.05,"DMA prefetch\n64 GB/s",C["red"],fs=6.7,bold=True,edge=C["redink"])
 eng3=box(ax,.64,.225,.105,.05,"GPU staging +\nprojection",C["red"],fs=6.7,bold=True,edge=C["redink"])
 for a_,b_ in [(eng1,eng2),(eng2,eng3)]: ar(ax,r(a_),l(b_),color=C["redink"],lw=.8)
 ar(ax,t(eng3),(.955,.35),color=C["redink"],ls="--",lw=.8,rad=-.15)
 label(ax,.525,.20,"Engram branch only at layers 1 and 14 · visible tail = (1 − overlap) × B_lookup / BW_DMA",fontsize=6.7,color=C["redink"])
 # formula labels layer
 label(ax,.10,.325,"max(F/P,B/BW)",fontsize=6.2);label(ax,.39,.325,"P = visible token pairs",fontsize=6.2);label(ax,.52,.325,"2×X×(R−1)/R/BW",fontsize=6.1);label(ax,.68,.445,"GEMM + topk",fontsize=6.1)
 # scheduler
 arrival=box(ax,.055,.105,.10,.06,"Request\narrival",C["purple"],fs=7.0,bold=True)
 admit=box(ax,.20,.105,.11,.06,"Chunk admission\nmax tokens",C["purple"],fs=6.8)
 pref=box(ax,.35,.105,.11,.06,"Prefill chunks\nΣ critical path",C["blue"],fs=6.8,bold=True)
 queue=box(ax,.50,.105,.11,.06,"Continuous\nBatch queue",C["purple"],fs=6.8)
 dec=box(ax,.65,.105,.11,.06,"Decode step\n+ KV append",C["blue"],fs=6.8,bold=True)
 draft=box(ax,.80,.105,.11,.06,"DSpark\nverify / accept",C["green"],fs=6.8)
 for a_,b_ in [(arrival,admit),(admit,pref),(pref,queue),(queue,dec),(dec,draft)]: ar(ax,r(a_),l(b_),lw=.9)
 # outputs metrics
 m1=box(ax,.20,.055,.14,.035,"TTFT = first token − arrival",C["yellow"],fs=6.5,bold=True)
 m2=box(ax,.43,.055,.14,.035,"TPOT = Δtime / accepted tokens",C["yellow"],fs=6.5,bold=True)
 m3=box(ax,.66,.055,.18,.035,"Throughput = tokens / makespan",C["yellow"],fs=6.5,bold=True)
 for src,dst in [(pref,m1),(draft,m2),(queue,m3)]: ar(ax,b(src),t(dst),color=C["muted"],ls="--",lw=.75)
 # legend
 label(ax,.89,.18,"solid  serial dependency",ha="left",fontsize=6.6,color=C["ink"])
 label(ax,.89,.16,"dashed  parallel / side-path join",ha="left",fontsize=6.6,color=C["redink"])
 label(ax,.89,.14,"all times are theory estimates",ha="left",fontsize=6.6,color=C["muted"])
 fig.savefig(OUT,dpi=300,bbox_inches="tight",facecolor="white")
 fig.savefig(DOC,dpi=300,bbox_inches="tight",facecolor="white")
 print(OUT)
if __name__=="__main__": main()
