import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(2)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]; W9=base["9.weight"]
F=np.load("work/feats_002.npy").astype(np.float32)
pre=F@W7.T+b7
x=T.x.astype(int); full=T.full; V=T.q.max(1)
zones={"pit1":(1030,1100),"pit2":(1310,1375),"pre1":(940,1020),"post1":(1140,1230),"pre2":(1230,1300),"early":(330,430)}
act=(np.maximum(pre[full],0)>0).mean(0)>0.002
m={k:full&(x>=a)&(x<=b)&(V>40) for k,(a,b) in zones.items()}
print({k:int(v.sum()) for k,v in m.items()})
other=full&(V>40)&~m["pit1"]&~m["pit2"]
mean=lambda mm: np.maximum(pre[mm],0).mean(0)
p1=mean(m["pit1"]); p2=mean(m["pit2"]); o=mean(other)
score=np.minimum(p1,p2)-o
order=np.argsort(-score)
print("units most specific to pit approaches (mean act pit1, pit2, elsewhere; frac active in each):")
for u in order[:14]:
    fa=lambda mm: (pre[mm,u]>0).mean()
    print(f"  h{u:3d} pit1 {p1[u]:5.1f} ({fa(m['pit1']):.2f}) pit2 {p2[u]:5.1f} ({fa(m['pit2']):.2f}) else {o[u]:5.1f} ({fa(other):.2f}) | W9 col {W9[:,u]}")
