import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(1)
F=np.load("work/feats_001.npy").astype(np.float32).reshape(-1,64,7,7)
full=T.full
# running states: x advanced >=10 over previous step and next step (scrolling), full stack
dx=np.zeros(T.n); dx[1:]=T.x[1:].astype(int)-T.x[:-1].astype(int)
run=full&(dx>=10)&(np.roll(dx,1)>=10)&(np.roll(dx,2)>=10)
print("running states:", run.sum())
ph=(T.x.astype(int)%16)
# for each channel at bottom-row cells (row 6, cols 0..6) compute how much of variance is explained by phase bins (16 bins)
best=[]
for ch in range(64):
    for r in (5,6):
        for c in range(7):
            v=F[run,ch,r,c]
            if v.std()<0.3: continue
            means=np.array([v[ph[run]==p].mean() if (ph[run]==p).sum()>3 else np.nan for p in range(16)])
            ok=~np.isnan(means)
            # between-phase variance fraction
            tot=v.var()
            pred=means[ph[run]]
            good=~np.isnan(pred)
            r2=1-((v[good]-pred[good])**2).mean()/tot
            best.append((r2,ch,r,c,v.mean(),v.std()))
best.sort(reverse=True)
print("features best explained by x mod 16 during running (r2, ch, row, col, mean, sd):")
for b in best[:25]: print("  r2 %.2f ch %d row %d col %d mean %.2f sd %.2f"%b)
