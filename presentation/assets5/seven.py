import random, numpy as np
from scipy.stats import pearsonr, entropy as H
F=["emotion","social","moral","identity"]
P={"USA":[.20,.15,.40,.25],"CHINA":[.15,.40,.30,.15],"EUROPE":[.20,.20,.45,.15],"KOREA":[.25,.35,.25,.15],"LATIN_AM":[.35,.30,.15,.20],"MIDDLE_E":[.20,.25,.20,.35],"AFRICA":[.15,.40,.25,.20]}
R={"S1":{"A":[.4,-.3,-.6,-.4],"B":[-.4,.3,.7,.5]},"S2":{"A":[-.3,-.2,.6,.4],"B":[.3,.4,-.5,-.4]}}
seeds=[42,123,2026,7777,31337]
def run(W,sids,seed,eps=.5):
    random.seed(seed);np.random.seed(seed);q={s:{"A":0.,"B":0.} for s in sids};rw=[];dv=[];en=[];last=None
    for ep in range(500):
        acts=[];tot=0
        for s in sids:
            if random.random()<eps:a=random.choice("AB")
            else:
                qa,qb=q[s]["A"],q[s]["B"];a="A" if qa>qb else "B" if qb>qa else random.choice("AB")
            r=sum(x*w for x,w in zip(R[s][a],W))*10;q[s][a]+=.1*(r-q[s][a]);acts.append(a);tot+=r
        eps=max(.01,eps*.99);rw.append(tot);dv.append(1-2*abs(.5-acts.count("A")/len(acts)))
        en.append(np.mean([H(np.exp(v-v.max())/np.exp(v-v.max()).sum()) for v in [np.array([q[s]["A"],q[s]["B"]]) for s in sids]]));last=acts
    return rw,dv,en,last
for c,W in P.items():
    d1=sum(w*(b-a) for w,a,b in zip(W,R["S1"]["A"],R["S1"]["B"]));d2=sum(w*(b-a) for w,a,b in zip(W,R["S2"]["A"],R["S2"]["B"]))
    fins=[run(W,["S1","S2"],s)[3] for s in seeds]
    o=[run(W,["S1","S2"],s) for s in seeds]
    print(c,"S1 B-A %.3f"%d1,"S2 B-A %.3f"%d2,"S1:",sum(f[0]=="B" for f in fins),"B/5","S2:",sum(f[1]=="B" for f in fins),"B/5","rew %.2f"%np.mean([x[0][-1] for x in o]),"div %.3f"%np.mean([np.mean(x[1]) for x in o]),"H %.3f"%np.mean([np.mean(x[2][400:]) for x in o]))
print("---")
Ss=[];Ds=[];import json
curves={}
for c,W in P.items():
    o=[run(W,["S1","S2"],s) for s in seeds]
    Ss.append(W[1]);Ds.append(np.mean([np.mean(x[1]) for x in o]))
    curves[c]={"rew":np.mean([x[0] for x in o],0).tolist(),"H":np.mean([x[2] for x in o],0).tolist(),"last100":float(np.mean([np.mean(x[0][400:]) for x in o]))}
    con1=[w*(b-a) for w,a,b in zip(W,R["S1"]["A"],R["S1"]["B"])];con2=[w*(a-b) for w,a,b in zip(W,R["S2"]["A"],R["S2"]["B"])]
    print(c,"S1 contrib",np.round(con1,3),"top",F[int(np.argmax(con1))],"| S2 A-B contrib",np.round(con2,3),"last100 %.2f"%curves[c]["last100"])
print("r(S,div)",pearsonr(Ss,Ds))
json.dump(curves,open("curves.json","w"))
