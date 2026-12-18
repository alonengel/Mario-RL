import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
pre=np.load("work/pre_000.npy")
V=T.q.max(1); full=T.full
for u in [349,122,432,322]:
    p=pre[full,u]
    print(f"pre{u}: quantiles all", np.quantile(p,[0,0.01,0.05,0.25,0.5,0.75,0.95,0.99,1]))
    for lo,hi in [(-100,6),(6,40),(40,70),(70,300)]:
        m=full&(V>=lo)&(V<hi)
        print(f"    V[{lo},{hi}) n={m.sum()}", np.quantile(pre[m,u],[0,0.05,0.25,0.5,0.75,0.95,1]))
# dead units: pre-activation ranges, to pick spare units
dead=np.flatnonzero((T.h>0).mean(0)==0)
mx=pre[full][:,dead].max(0)
print("dead units max pre (closest to firing):", np.sort(mx)[-10:], "min of max:", mx.min())
print("most negative-max dead units:", dead[np.argsort(mx)[:12]], np.sort(mx)[:12])
w=dict(np.load("base.npz"))
print("W9 col norms of those:", np.linalg.norm(w["9.weight"][:,dead[np.argsort(mx)[:12]]],axis=0))
print("b7 of those:", w["7.bias"][dead[np.argsort(mx)[:12]]])
