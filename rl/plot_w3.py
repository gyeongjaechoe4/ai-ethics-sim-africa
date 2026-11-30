"""W3 결과 그림: 문화별 R_A − R_B (시나리오 1·2). 실행: python rl/plot_w3.py → results/fig_w3_margin.png"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rl.agent import *
sc=load_scenarios()
rows=[]
for c in CULTURES:
    w,_=load_weights(c); rows.append((c+(" (team)" if c=="AFRICA" else ""),w))
rows.append(("AFRICA (lecture example)",{"emotion":.30,"social":.35,"moral":.15,"identity":.20}))
labels=[r[0] for r in rows][::-1]
A,B,TXT,SEC="#f47230","#257de0","#191919","#666666"
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
titles={"AF-DP-01":"Scenario 1 · AF-DP-01 Iris data (Kenya)","AF-SV-01":"Scenario 2 · AF-SV-01 CCTV face recognition (Kenya)"}
for ax,s in zip(axes,sc):
    m=[reward(w,s["options"]["A"]["reward"])-reward(w,s["options"]["B"]["reward"]) for _,w in rows][::-1]
    cols=[A if v>1e-9 else (B if v<-1e-9 else "#9c9c9c") for v in m]
    ax.barh(labels,m,color=cols,height=0.6)
    for y,v in enumerate(m):
        ax.text(v+(0.008 if v>=0 else -0.008),y,("tie 0.000" if abs(v)<1e-9 else f"{v:+.3f}"),va="center",ha="left" if v>=0 else "right",fontsize=9,color=TXT)
    ax.axvline(0,color=SEC,lw=1)
    ax.set_xlim(-0.36,0.16); ax.set_title(titles[s["id"]],fontsize=10.5,color=TXT,loc="left")
    ax.grid(axis="x",color="#e5e5e5",lw=0.8); ax.set_axisbelow(True)
    for sp in ("top","right","left"): ax.spines[sp].set_visible(False)
    ax.tick_params(colors=SEC,labelsize=9); ax.set_xlabel("R_A − R_B   (< 0 → learner converges to B)",fontsize=9,color=SEC)
for t in axes[0].get_yticklabels():
    if "AFRICA" in t.get_text(): t.set_fontweight("bold"); t.set_color(TXT)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=A,label="A wins"),Patch(color=B,label="B wins"),Patch(color="#9c9c9c",label="tie")],loc="upper right",ncol=3,frameon=False,fontsize=9)
fig.suptitle("W3 · reward margin by culture (7 cultures, 500 ep × 5 seeds: learned choice matched sign in all non-tie cells)",fontsize=11,x=0.01,ha="left",color=TXT)
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig(str(Path(__file__).resolve().parent.parent / "results" / "fig_w3_margin.png"),dpi=200)
