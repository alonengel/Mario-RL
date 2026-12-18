import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
call=3
T=Trace(call)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]; W9=base["9.weight"]
F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
pre=F@W7.T+b7
x=T.x.astype(int); full=T.full; V=T.q.max(1)
x0,x1=int(sys.argv[1]),int(sys.argv[2])
zone=full&(x>=x0)&(x<=x1)
other=full&~((x>=x0-40)&(x<=x1+40))
print("zone n",zone.sum(),"other n",other.sum())
# for each unit: threshold separation using pre-activation: zone q10 vs other q99
res=[]
for u in range(512):
    z=pre[zone,u]; o=pre[other,u]
    lo=np.quantile(z,0.1); hi=np.quantile(o,0.995)
    res.append((lo-hi,u,lo,np.median(z),hi,np.quantile(o,0.5)))
res.sort(reverse=True)
print("units whose pre-activation is high in the zone and low elsewhere (zone q10 - other q99.5):")
for d,u,lo,med,hi,om in res[:12]:
    print(f"  u{u:3d} margin {d:6.1f} zone q10 {lo:6.1f} med {med:6.1f} | other q99.5 {hi:6.1f} med {om:6.1f} | W9 {W9[:,u]}")
res2=[]
for u in range(512):
    z=pre[zone,u]; o=pre[other,u]
    hi=np.quantile(z,0.9); lo=np.quantile(o,0.005)
    res2.append((lo-hi,u,hi,np.median(z),lo,np.quantile(o,0.5)))
res2.sort(reverse=True)
print("units low in the zone and high elsewhere (other q0.5 - zone q90):")
for d,u,hi,med,lo,om in res2[:6]:
    print(f"  u{u:3d} margin {d:6.1f} zone q90 {hi:6.1f} med {med:6.1f} | other q0.5 {lo:6.1f} med {om:6.1f}")
