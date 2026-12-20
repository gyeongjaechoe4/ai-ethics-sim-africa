import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
c=json.load(open("curves.json"))
plt.rcParams.update({"font.size":13,"axes.edgecolor":"#bdbdbd","axes.labelcolor":"#494949","xtick.color":"#8a8a8a","ytick.color":"#8a8a8a"})
fig,(a1,a2)=plt.subplots(1,2,figsize=(16,6.2),facecolor="#f9f9f9")
greys=["#c9c9c9","#b5b5b5","#a2a2a2","#8f8f8f","#7c7c7c","#d8d8d8"]
k=0
for name,d in c.items():
    if name=="AFRICA": col,lw,z="#222222",3.2,5
    elif name=="LATIN_AM": col,lw,z="#7a7a7a",2.2,4
    else: col,lw,z=greys[k%6],1.6,2; k+=1
    x=np.arange(1,501); rr=np.array(d["rew"]); r=np.array([rr[max(0,i-9):i+1].mean() for i in range(500)])
    ls="--" if name=="LATIN_AM" else "-"; a1.plot(x,r,color=col,lw=lw,zorder=z,label=name,ls=ls); a2.plot(x,d["H"],color=col,lw=lw,zorder=z,label=name,ls=ls)
for a,t,y in [(a1,"Episode reward (S1+S2, 10-ep avg)","reward"),(a2,"Strategy entropy","entropy")]:
    a.set_facecolor("#f9f9f9"); a.set_title(t,color="#494949",loc="left",fontsize=15); a.set_xlabel("episode"); a.grid(alpha=.25)
    for s in ["top","right"]: a.spines[s].set_visible(False)
a2.axhline(.3,ls="--",c="#8a8a8a",lw=1)
h,l=a1.get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=12,loc="lower center",ncol=7); fig.subplots_adjust(bottom=.2)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig("appE_curves.png",dpi=150,facecolor="#f9f9f9")
