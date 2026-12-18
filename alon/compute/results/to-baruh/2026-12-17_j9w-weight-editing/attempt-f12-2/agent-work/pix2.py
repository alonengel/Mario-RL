import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(linewidth=300)
def show(call, ep, s0, n, r0=66, r1=72):
    T=Trace(call)
    rows=[np.flatnonzero((T.ep==ep)&(T.st==s))[0] for s in range(s0,s0+n)]
    # find mario cols: columns left of the pipe where pixels differ from 137 in rows 67-71
    p0=T.pic[rows[0]]
    dev=(np.abs(p0[67:72,:45].astype(int)-137)>4).sum(0)
    print(f"call {call} ep {ep} steps {s0}..{s0+n-1} x {[int(T.x[i]) for i in rows]} acts {[int(T.a[i]) for i in rows]}")
    print(" col deviation count rows67-71:", dev)
    cols=np.flatnonzero(dev>=2)
    c0=max(cols.max()-12,0) if len(cols) else 20
    c1=min(c0+14,84)
    for r in range(r0,r1):
        print("   "+"   |".join("".join(f"{v:4d}" for v in T.pic[i][r,c0:c1]) for i in rows[:4]))
    print()
    for r in range(r0,r1):
        print("   "+"   |".join("".join(f"{v:4d}" for v in T.pic[i][r,c0:c1]) for i in rows[4:8]))
show(0,5,140,8)
show(1,15,120,8)
