import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/tmp/font/NotoSansKR.otf'); fm.fontManager.addfont('/tmp/font/NotoSansKR-Bold.otf')
plt.rcParams.update({'font.family':'Noto Sans KR','axes.unicode_minus':False,'font.size':20,'axes.edgecolor':'#9a9a9a','axes.labelcolor':'#494949','xtick.color':'#6a6a6a','ytick.color':'#6a6a6a','figure.facecolor':'#f9f9f9','axes.facecolor':'#f9f9f9'})
E='/mnt/project-files/presentation/wakanda-bundle/experiments/'; S=[42,123,2026,7777,31337]
L=lambda r:[pd.read_csv(f'{E}{r}/seed_{s}.csv') for s in S]
x=np.arange(1,501); D='#2b2b2b'; G='#8a8a8a'; LG='#bdbdbd'
def band(ax,m,c,lab,lw=2.4,ls='-'):
    mu,sd=m.mean(0),m.std(0,ddof=1); ax.plot(x,mu,c=c,lw=lw,ls=ls,label=lab); ax.fill_between(x,mu-sd,mu+sd,color=c,alpha=.18,lw=0)
def clean(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.grid(axis='y',color='#e3e3e3',lw=.8)
# Fig 1
fig,(a,b)=plt.subplots(1,2,figsize=(15.8,6.1))
m=np.array([d.reward.rolling(10,min_periods=1).mean() for d in L('R3_S1S2_main')]); band(a,m,D,'S1+S2 합동 (평균 ± SD)')
a.axhline(4.4,ls='--',c=G,lw=1.2); a.text(500,4.55,'최대 4.40 = S1 B + S2 A',ha='right',color=G,fontsize=18)
a.set(xlabel='에피소드',ylabel='보상 (10판 이동평균)'); a.set_title('총 보상',loc='left',color='#494949',fontweight='bold'); clean(a); a.legend(frameon=False,loc='lower right')
for r,c,lab,ls in [('R2_S2_only',LG,'S2 단독 → 0.572','-'),('R3_S1S2_main',D,'S1+S2 합동 → 0.295','-'),('R1_S1_only',G,'S1 단독 → 0.017','--')]:
    band(b,np.array([d.entropy for d in L(r)]),c,lab,ls=ls)
b.axhline(.3,ls=':',c=G,lw=1.2); b.text(300,.255,'H3 하한 0.3',ha='center',color=G,fontsize=18)
b.set(xlabel='에피소드',ylabel='전략 엔트로피 (망설임)',ylim=(0,.72)); b.set_title('전략 엔트로피',loc='left',color='#494949',fontweight='bold'); clean(b); b.legend(frameon=False,loc='upper right',bbox_to_anchor=(1,.78))
fig.tight_layout(); fig.savefig('/tmp/f5/fig5_curve.png',dpi=150)
# Fig 2
fig,(a,b)=plt.subplots(1,2,figsize=(15.8,6.1),gridspec_kw={'width_ratios':[1.6,1]})
ds=L('R3_S1S2_main'); X=np.concatenate([d.diversity for d in ds]); Y=np.concatenate([d.reward for d in ds])
df=pd.DataFrame({'x':X,'y':np.round(Y,2)}); g=df.groupby(['x','y']).size().reset_index(name='n')
lab={4.4:'S1 B · S2 A',3.35:'S1 B · S2 B',-1.85:'S1 A · S2 A',-2.9:'S1 A · S2 B'}
a.scatter(g.x,g.y,s=90+np.sqrt(g.n)*30,c=[D if v==4.4 else G for v in g.y],alpha=.85,lw=0)
z=np.polyfit(X,Y,1); xs=np.linspace(0,1,20); a.plot(xs,np.poly1d(z)(xs),c=D,lw=1.6,ls='--')
for _,q in g.iterrows():
    a.text(q.x+(-.06 if q.x>.5 else .06),q.y,f"{lab.get(round(q.y,2),'')}  {int(q.n):,}판",ha='right' if q.x>.5 else 'left',va='center',fontsize=18,color='#494949')
r=np.corrcoef(X,Y)[0,1]; a.set_xlim(-.15,1.15)
a.set(xlabel='다양성 (0 = 한 선택만, 1 = A·B 하나씩)',ylabel='에피소드 보상'); a.set_title(f'S1+S2 합동 · 5시드 2,500판 (pooled r = {r:.2f})',loc='left',color='#494949',fontweight='bold'); clean(a)
rs=[pd.Series(d.diversity).corr(d.reward) for d in ds]
yb=np.arange(5)[::-1]; b.barh(yb,rs,color=LG,height=.55); 
for y,v in zip(yb,rs): b.text(.94,y,f'{v:.3f}',va='center',ha='right',color='#494949')
b.axvline(np.mean(rs),c=D,lw=1.6,ls='--'); b.text(np.mean(rs)-.02,5.0,f'평균 {np.mean(rs):.3f} ± {np.std(rs,ddof=1):.3f}',ha='right',color=D,fontsize=18)
b.set_yticks(yb,[f'seed {s}' for s in S]); b.set(xlim=(0,.96),ylim=(-.6,5.4),xlabel='Pearson r (다양성–보상)'); b.set_title('시드별 상관',loc='left',color='#494949',fontweight='bold'); clean(b); b.grid(axis='x',color='#e3e3e3'); b.grid(axis='y',visible=False)
fig.tight_layout(); fig.savefig('/tmp/f5/fig5_corr.png',dpi=150)
print(r, rs, np.mean(rs))
