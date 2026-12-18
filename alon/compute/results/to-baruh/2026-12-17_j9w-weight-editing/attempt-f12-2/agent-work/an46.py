import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]; W9=base["9.weight"]
T=Trace(6)
F=np.load("work/feats_006.npy").astype(np.float32)
pre=F@W7.T+b7
ontop_eps=[2,6,10,12,17,20,21,22,26,7,11,24]   # crossed pipe 2 by the standing jump from its foot
fly_eps=[0,1,9,13,15,16,19,28,25,8,27,14]       # running jump over pipe 2
x=T.x.astype(int)
def last_pass(ep,x0,x1):
    rows=np.flatnonzero((T.ep==ep)&(x>=x0)&(x<=x1)&T.full)
    if len(rows)==0: return rows
    # keep the last contiguous block
    cut=np.flatnonzero(np.diff(rows)>1)
    return rows[cut[-1]+1:] if len(cut) else rows
top=np.concatenate([last_pass(e,606,638) for e in ontop_eps]); fly=np.concatenate([last_pass(e,606,638) for e in fly_eps])
other=np.flatnonzero(T.full&~((x>=596)&(x<=648)))
print("on-top states", len(top), "fly-over states", len(fly), "other", len(other))
res=[]
for u in range(512):
    t=pre[top,u]; o=np.concatenate([pre[fly,u],pre[other,u]])
    lo=np.quantile(t,0.15); hi=np.quantile(o,0.995)
    res.append((lo-hi,u,lo,np.median(t),hi,np.quantile(pre[fly,u],0.95)))
res.sort(reverse=True)
print("units high on top of pipe 2 and low everywhere else (top q15 - rest q99.5):")
for d,u,lo,med,hi,fl in res[:10]:
    print(f"  u{u:3d} margin {d:6.1f} top q15 {lo:6.1f} med {med:6.1f} | rest q99.5 {hi:6.1f} fly q95 {fl:6.1f} | W9[4]-W9[3] {W9[4,u]-W9[3,u]:5.2f}")
# urge on the pipe top
print("on-top states: Q4-Q3 quantiles", np.quantile(T.q[top,4]-T.q[top,3],[.1,.25,.5,.75,.9]))
