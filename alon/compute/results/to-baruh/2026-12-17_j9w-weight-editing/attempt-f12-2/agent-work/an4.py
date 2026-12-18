import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
T=Trace(0)
w=dict(np.load("base.npz"))
W9=w["9.weight"]; b9=w["9.bias"]
H=T.h; V=T.q.max(1)
act=np.flatnonzero((H>0).mean(0)>0)
coll=V<6
print("b9", b9)
print("unit: frac_active_all, mean_coll, mean_norm(V>40), frac_active_coll | W9 column")
for u in act:
    print(f"h{u:3d} fa {np.mean(H[:,u]>0):.3f} mc {H[coll,u].mean():6.2f} mn {H[V>40,u].mean():6.2f} fac {np.mean(H[coll,u]>0):.3f} | {W9[:,u]}")
