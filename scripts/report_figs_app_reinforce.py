import random, numpy as np, sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from scipy.stats import pearsonr, entropy as H
from rl.scenario_io import load_normalized
from rl.agent import W3_SCENARIOS
import yaml, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F=("emotion","social","moral","identity")
sc=[s for s in load_normalized(str(__import__('pathlib').Path(__file__).resolve().parents[1])+'/data/scenarios.json') if s.get("source_id",s["sid"]) in W3_SCENARIOS]
P=yaml.safe_load(open(str(__import__('pathlib').Path(__file__).resolve().parents[1])+'/rl/reference_presets.yaml'))['cultures']
SEEDS=(42,123,2026,7777,31337)
def run(w,seed,eps=500):
    random.seed(seed);np.random.seed(seed)
    q={s['sid']:{'A':0.,'B':0.} for s in sc};e=0.5;R=[];D=[];E=[]
    for ep in range(eps):
        a_l=[];r=0
        for s in sc:
            if random.random()<e:a=random.choice(['A','B'])
            else:
                qs=q[s['sid']];a='A' if qs['A']>qs['B'] else 'B' if qs['B']>qs['A'] else random.choice(['A','B'])
            rw=sum(s['rewards'][a][k]*w[k] for k in F)*10
            q[s['sid']][a]+=0.1*(rw-q[s['sid']][a]);a_l.append(a);r+=rw
        e=max(0.01,e*0.99);R.append(r);D.append(1-2*abs(.5-a_l.count('A')/2))
        ent=[]
        for v in q.values():
            x=np.array([v['A'],v['B']]);x=x-x.max();p=np.exp(x)/np.exp(x).sum();ent.append(H(p))
        E.append(np.mean(ent))
    return np.array(R),np.array(D),np.array(E),q
res={c:[run({k:float(P[c][k]) for k in F},s) for s in SEEDS] for c in P}
col={'AFRICA':'#c8102e','KOREA':'#4a6fa5','LATIN_AM':'#e0a100','USA':'#555','EUROPE':'#888','CHINA':'#2a9d8f','MIDDLE_E':'#7b4ea3'}
sm=lambda x,k=20: np.convolve(x,np.ones(k)/k,mode='valid')
out=str(__import__('pathlib').Path(__file__).resolve().parents[1])+'/presentation/report-figs/'
plt.figure(figsize=(8,4.5))
for c in ['AFRICA','KOREA','LATIN_AM']:
    m=np.mean([r[0] for r in res[c]],0); plt.plot(range(20,501),sm(m),label=c,color=col[c],lw=2)
plt.xlabel('episode');plt.ylabel('total reward per episode (x10, 20-ep moving avg)');plt.title('Fig 1. Reward curve (5-seed mean)');plt.legend();plt.grid(alpha=.3);plt.tight_layout();plt.savefig(out+'fig1_reward_curve.png',dpi=200)
plt.figure(figsize=(8,4.5))
for c in ['AFRICA','KOREA','LATIN_AM']:
    m=np.mean([r[2] for r in res[c]],0); plt.plot(range(1,501),m,label=c,color=col[c],lw=2)
plt.xlabel('episode');plt.ylabel('strategy entropy (softmax of Q)');plt.title('Fig 2. Strategy entropy decay (5-seed mean)');plt.legend();plt.grid(alpha=.3);plt.tight_layout();plt.savefig(out+'fig2_entropy_decay.png',dpi=200)
# Fig3: 35 runs, last-100 mean diversity vs reward
xs=[];ys=[];cs=[]
for c in P:
    for r in res[c]: xs.append(r[1][-100:].mean());ys.append(r[0][-100:].mean());cs.append(c)
rr,pp=pearsonr(xs,ys)
plt.figure(figsize=(8,4.5))
for c in P:
    i=[j for j,x in enumerate(cs) if x==c]; plt.scatter([xs[j] for j in i],[ys[j] for j in i],label=c,color=col[c],s=50,edgecolor='k',lw=.4)
z=np.polyfit(xs,ys,1);t=np.linspace(min(xs),max(xs),10);plt.plot(t,np.polyval(z,t),'r--',lw=1)
plt.xlabel('diversity (last 100 ep mean, 0=one-sided, 1=balanced)');plt.ylabel('reward (last 100 ep mean, x10)')
plt.title(f'Fig 3. Diversity vs Reward, 7 cultures x 5 seeds (r={rr:.2f}, p={pp:.1e})');plt.legend(fontsize=8,ncol=2);plt.grid(alpha=.3);plt.tight_layout();plt.savefig(out+'fig3_diversity_reward.png',dpi=200)
S={}
for c in P:
    a=np.array([[r[0][-100:].mean(),r[2][-1],r[1][-100:].mean()]+list(pearsonr(r[1],r[0])) for r in res[c]])
    S[c]=dict(reward=[a[:,0].mean(),a[:,0].std(ddof=1)],entropy=[a[:,1].mean(),a[:,1].std(ddof=1)],div=[a[:,2].mean(),a[:,2].std(ddof=1)],r=[a[:,3].mean(),a[:,3].std(ddof=1)],pmax=a[:,4].max(),
      greedy=[ {k:('A' if v['A']>v['B'] else 'B') for k,v in r[3].items()} for r in res[c]])
print(json.dumps(S,indent=0,default=float)[:3000]); print('fig3 r',rr,pp)
