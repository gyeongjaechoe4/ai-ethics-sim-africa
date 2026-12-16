"""AFRICA-only Fig 1-3 for the final deck (app_reinforce.py logic, W3 scenarios, team weights, 5 seeds)."""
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
import pathlib,pandas as pd
from scipy.stats import pearsonr
w={k:float(P['AFRICA'][k]) for k in F}
res=[pd.DataFrame(dict(reward=R,diversity=D,entropy=E)) for R,D,E,_ in (run(w,s) for s in SEEDS)]
out=pathlib.Path(__file__).resolve().parents[1]/'presentation'/'report-figs-africa';out.mkdir(parents=True,exist_ok=True)
SEEDS=[42,123,2026,7777,31337];C='#c8102e'
sm=lambda x,k=20:np.convolve(x,np.ones(k)/k,mode='valid')
plt.figure(figsize=(8,4.5))
for s,d in zip(SEEDS,res): plt.plot(range(20,501),sm(d.reward.values),color=C,alpha=.25,lw=1)
m=np.mean([d.reward.values for d in res],0);plt.plot(range(20,501),sm(m),color=C,lw=2.5,label='AFRICA 5-seed mean')
plt.axhline(2.5,ls=':',color='k',label='max 2.50 (B/B)')
plt.xlabel('episode');plt.ylabel('total reward per episode (x10, 20-ep moving avg)');plt.title('Fig 1. AFRICA reward curve (thin = each seed)');plt.legend(loc='lower right');plt.grid(alpha=.3);plt.tight_layout();plt.savefig(out/'fig1_reward_curve_africa.png',dpi=200);plt.close()
plt.figure(figsize=(8,4.5))
for d in res: plt.plot(range(1,501),d.entropy.values,color=C,alpha=.25,lw=1)
m=np.mean([d.entropy.values for d in res],0);plt.plot(range(1,501),m,color=C,lw=2.5,label='AFRICA 5-seed mean')
plt.axhline(0.3,ls=':',color='k',label='H3 floor 0.3')
plt.xlabel('episode');plt.ylabel('strategy entropy (softmax of Q)');plt.title('Fig 2. AFRICA strategy entropy: first100 %.2f -> last100 %.2f'%(m[:100].mean(),m[400:].mean()));plt.legend();plt.grid(alpha=.3);plt.ylim(0,0.75);plt.tight_layout();plt.savefig(out/'fig2_entropy_decay_africa.png',dpi=200);plt.close()
d=pd.concat(res);r,p=pearsonr(d.diversity,d.reward)
plt.figure(figsize=(8,4.5));jit=np.random.default_rng(0).uniform(-.02,.02,len(d))
plt.scatter(d.diversity+jit,d.reward,s=8,alpha=.3,color=C)
z=np.polyfit(d.diversity,d.reward,1);xs=np.linspace(0,1,50);plt.plot(xs,np.poly1d(z)(xs),'k--',label='trend')
plt.xlabel('diversity per episode (0 = same answer in both, 1 = A in one, B in other)');plt.ylabel('total reward per episode');plt.title(f'Fig 3. AFRICA diversity vs reward, 5 seeds x 500 ep (r = {r:.2f})');plt.legend();plt.grid(alpha=.3);plt.tight_layout();plt.savefig(out/'fig3_diversity_reward_africa.png',dpi=200)
