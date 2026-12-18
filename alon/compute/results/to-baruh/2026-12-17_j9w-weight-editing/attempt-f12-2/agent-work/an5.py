import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
w=dict(np.load("base.npz"))
W9=w["9.weight"]; b9=w["9.bias"]
H=T.h; V=T.q.max(1)
S=[322,349,367,379,432,137,463,244,335,129,148,446]
print("units", S)
for xb in [594,722,898]:
    for ep in range(30):
        m=(T.ep==ep)&(T.x==xb)&(V<8)
        if m.sum()<3: continue
        hs=H[m][:,S]
        d43=T.q[m,4]-T.q[m,3]; d23=T.q[m,2]-T.q[m,3]
        print(f"x={xb} ep{ep:2d} n={m.sum():4d} mean {hs.mean(0)} sd349 {hs[:,1].std():.1f} | Q4-Q3 {d43.mean():5.1f}±{d43.std():.1f}  Q2-Q3 {d23.mean():5.1f}±{d23.std():.1f} | acts {np.bincount(T.a[m],minlength=12)}")
# refuge states
for ep,xr in [(3,612),(4,611),(15,611),(28,611),(24,812)]:
    m=(T.ep==ep)&(T.x==xr)&(V<8)
    hs=H[m][:,S]
    d43=T.q[m,4]-T.q[m,3]; d23=T.q[m,2]-T.q[m,3]
    print(f"refuge ep{ep:2d} x={xr} n={m.sum():4d} mean {hs.mean(0)} sd349 {hs[:,1].std():.1f} | Q4-Q3 {d43.mean():5.1f}±{d43.std():.1f}  Q2-Q3 {d23.mean():5.1f}±{d23.std():.1f}")
    print("     meanQ", T.q[m].mean(0))
