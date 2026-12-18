import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
Fs=[];lab=[];meta=[]
for call in (0,1,2):
    T=Trace(call)
    F=np.load(f"work/feats_{call:03d}.npy")
    A=np.isin(T.a,[2,4,5,7,9])
    dx=np.zeros(T.n); dx[1:]=T.x[1:].astype(int)-T.x[:-1].astype(int)
    # count of consecutive non-A actions BEFORE this row (within episode)
    nonA=np.zeros(T.n,int)
    for i in range(1,T.n):
        if T.ep[i]==T.ep[i-1]:
            nonA[i]=0 if A[i-1] else nonA[i-1]+1
    scroll=(dx>=10)&(np.roll(dx,1)>=10)
    ground=T.full&scroll&(nonA>=8)&(T.q.max(1)>60)
    air=T.full&scroll&((T.q[:,2]-T.q[:,3])>=15)
    if call>0:  # avoid duplicating identical early-episode states: keep only x>320 for later calls
        ground&=T.x>320; air&=T.x>320
    Fs.append(F[ground]); lab.append(np.zeros(ground.sum()))
    Fs.append(F[air]); lab.append(np.ones(air.sum()))
    print(call,"ground",ground.sum(),"air",air.sum())
F=np.concatenate(Fs).astype(np.float32).reshape(-1,64,7,7); y=np.concatenate(lab)
g=F[y==0]; a=F[y==1]
mg=g.mean(0); ma=a.mean(0); sg=g.std(0); sa=a.std(0)
d=(mg-ma)/np.sqrt((sg**2+sa**2)/2+1e-3)
order=np.argsort(-np.abs(d).ravel())
print("best separating conv features (dprime, ch,row,col, ground mean/sd, air mean/sd):")
for k in order[:40]:
    ch,r,c=np.unravel_index(k,(64,7,7))
    # overlap: fraction of air above ground's 10th percentile etc.
    lo=np.quantile(g[:,ch,r,c],0.05); hi=np.quantile(a[:,ch,r,c],0.95)
    print(f"  d'={d[ch,r,c]:5.2f} ch {ch:2d} r {r} c {c} ground {mg[ch,r,c]:5.2f}±{sg[ch,r,c]:4.2f} air {ma[ch,r,c]:5.2f}±{sa[ch,r,c]:4.2f}  ground q05 {lo:5.2f} air q95 {hi:5.2f}")
np.save("work/ga_F.npy",F.reshape(len(F),-1)); np.save("work/ga_y.npy",y)
