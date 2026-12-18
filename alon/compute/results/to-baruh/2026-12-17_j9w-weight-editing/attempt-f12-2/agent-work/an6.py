import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
T=Trace(0)
H=T.h; V=T.q.max(1)
S=[322,349,367,379,432,137,463,244,335,129]
bins=[(-100,6),(6,20),(20,40),(40,70),(70,200)]
for u in S:
    s=f"h{u}: "
    for lo,hi in bins:
        m=(V>=lo)&(V<hi)
        s+=f" V[{lo},{hi}) n={m.sum()} mean {H[m,u].mean():5.1f} p>1 {np.mean(H[m,u]>1):.2f} p>5 {np.mean(H[m,u]>5):.2f} q10 {np.quantile(H[m,u],0.1):4.1f} |"
    print(s)
# in stuck states, distribution of h322
m=V<6
print("h322 quantiles in V<6:", np.quantile(H[m,322],[0,0.01,0.05,0.25,0.5,0.75,0.95,1]))
print("h349 quantiles in V<6:", np.quantile(H[m,349],[0,0.01,0.05,0.25,0.5,0.75,0.95,1]))
# normal states with h322>5: what are they
m=(V>40)&(H[:,322]>3)
print("normal states with h322>3:", m.sum())
idx=np.flatnonzero(m)[:40]
for i in idx: print(T.ep[i],T.st[i],T.x[i],T.a[i],round(float(V[i]),1),H[i,[322,349,432]])
