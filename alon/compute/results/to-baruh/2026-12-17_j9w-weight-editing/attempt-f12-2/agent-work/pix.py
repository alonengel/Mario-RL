import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(linewidth=300)
T=Trace(0)
def dump(ep, st, r0=40, r1=76, c0=20, c1=60):
    i=np.flatnonzero((T.ep==ep)&(T.st==st))[0]
    p=T.pic[i]
    print(f"ep {ep} step {st} x {T.x[i]} a {T.a[i]} rows {r0}-{r1} cols {c0}-{c1}")
    print("     "+"".join(f"{c:4d}" for c in range(c0,c1)))
    for r in range(r0,r1):
        print(f"{r:3d}: "+"".join(f"{v:4d}" for v in p[r,c0:c1]))
dump(5,150)
dump(5,160)
