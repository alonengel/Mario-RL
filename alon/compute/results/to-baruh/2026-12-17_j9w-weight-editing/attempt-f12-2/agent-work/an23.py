import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
T=Trace(0)
F=np.load("work/feats_000.npy").astype(np.float32).reshape(-1,64,7,7)
doom_eps=[0,7,8,11,16,27]
# ground: doom episodes, steps with S-doom (V<60) and x in [265,300]
V=T.q.max(1)
ground=T.full&np.isin(T.ep,doom_eps)&(T.x>=265)&(T.x<=300)&(V<60)
air=T.full&~np.isin(T.ep,doom_eps+[29])&(T.x>=265)&(T.x<=300)&((T.q[:,2]-T.q[:,3])>=15)
# keep only first pass (step<70)
ground&=T.st<70; air&=T.st<70
print("ground n",ground.sum(),"air n",air.sum())
g=F[ground]; a=F[air]
mg=g.mean(0); ma=a.mean(0); sg=g.std(0); sa=a.std(0)
d=(mg-ma)/np.sqrt((sg**2+sa**2)/2+0.01)
order=np.argsort(-np.abs(d).ravel())
print("conv features separating ground(doom) vs air(clean) at x 265-300:")
for k in order[:45]:
    ch,r,c=np.unravel_index(k,(64,7,7))
    print(f"  d'={d[ch,r,c]:6.2f} ch {ch:2d} r {r} c {c} ground {mg[ch,r,c]:5.2f}±{sg[ch,r,c]:4.2f} [min {g[:,ch,r,c].min():.2f} max {g[:,ch,r,c].max():.2f}]  air {ma[ch,r,c]:5.2f}±{sa[ch,r,c]:4.2f} [min {a[:,ch,r,c].min():.2f} max {a[:,ch,r,c].max():.2f}]")
