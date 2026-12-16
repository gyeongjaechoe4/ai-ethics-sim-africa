"""AFRICA B-choice rate per scenario (app_reinforce.py logic, W3 scenarios, team weights, 5 seeds)."""
import random, pathlib, numpy as np, yaml, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from rl.scenario_io import load_normalized
from rl.agent import W3_SCENARIOS
F=("emotion","social","moral","identity")
sc=[s for s in load_normalized(str(ROOT/'data/scenarios.json')) if s.get("source_id",s["sid"]) in W3_SCENARIOS]
w={k:float(v) for k,v in yaml.safe_load(open(ROOT/'rl/reference_presets.yaml'))['cultures']['AFRICA'].items()}
SEEDS=(42,123,2026,7777,31337)
def run(seed):
    random.seed(seed);np.random.seed(seed);q={s['sid']:{'A':0.,'B':0.} for s in sc};e=0.5;B={s['sid']:[] for s in sc}
    for ep in range(500):
        for s in sc:
            if random.random()<e:a=random.choice(['A','B'])
            else:
                qs=q[s['sid']];a='A' if qs['A']>qs['B'] else 'B' if qs['B']>qs['A'] else random.choice(['A','B'])
            rw=sum(s['rewards'][a][k]*w[k] for k in F)*10;q[s['sid']][a]+=0.1*(rw-q[s['sid']][a]);B[s['sid']].append(a=='B')
        e=max(0.01,e*0.99)
    return B,q
runs=[run(s) for s in SEEDS];out=ROOT/'presentation'/'report-figs-africa'
names={sc[0]['sid']:'Scenario 1 iris (B = ban)',sc[1]['sid']:'Scenario 2 CCTV (B = hold)'}
sm=lambda x,k=20:np.convolve(x,np.ones(k)/k,mode='valid')
for i,s in enumerate(sc):
    sid=s['sid'];plt.figure(figsize=(8,5.2))
    for B,q in runs: plt.plot(range(20,501),sm(np.array(B[sid],float)),color='#c8102e',alpha=.25,lw=1)
    m=np.mean([np.array(B[sid],float) for B,_ in runs],0);plt.plot(range(20,501),sm(m),color='#c8102e',lw=2.5,label='AFRICA 5-seed mean')
    last=m[400:].mean();qa=np.mean([q[sid]['A'] for _,q in runs]);qb=np.mean([q[sid]['B'] for _,q in runs])
    plt.ylim(0,1.05);plt.xlabel('episode');plt.ylabel('share of B choices (20-ep moving avg)')
    plt.title(f'{names[sid]}: last-100 B share {last:.0%} | final Q(A) {qa:.2f}, Q(B) {qb:.2f}')
    plt.legend(loc='lower right');plt.grid(alpha=.3);plt.tight_layout();plt.savefig(out/f'brate_s{i+1}_africa.png',dpi=200);plt.close()
    print(sid,last,qa,qb,[ (np.array(B[sid][400:]).mean()) for B,_ in runs])
