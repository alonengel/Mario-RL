import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
w=dict(np.load("base.npz")); W9=w["9.weight"]
H=T.h
act=np.flatnonzero((H>0).mean(0)>0)
wm=W9.mean(0)
def table(ep, steps):
    rows=[np.flatnonzero((T.ep==ep)&(T.st==s))[0] for s in steps]
    print(f"=== ep {ep} steps {steps}; x {[int(T.x[i]) for i in rows]} a {[int(T.a[i]) for i in rows]} V {[round(float(T.q[i].max()),1) for i in rows]}")
    print("unit  wmean | activations ... | contribution to meanQ ...")
    for u in act:
        a=H[rows,u]
        if a.max()<1.0: continue
        print(f"h{u:3d} {wm[u]:6.2f} | "+" ".join(f"{v:6.1f}" for v in a)+" | "+" ".join(f"{v*wm[u]:6.1f}" for v in a))
table(8,[38,39,40,41,42,43,44])
table(3,[28,29,30,31,32,33,34])
