import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
H=T.h
units=[322,349,432,137,463,244,335,129,367,379]
def show(ep, x0, x1, maxrows=30):
    rows=np.flatnonzero((T.ep==ep)&(T.x>=x0)&(T.x<=x1))[:maxrows]
    print(f"--- ep {ep}; step x a | maxQ Q0 Q3 Q4 Q2 Q7 | "+" ".join(f"h{u}" for u in units))
    for i in rows:
        q=T.q[i]
        print(f"{T.st[i]:4d} {T.x[i]:4d} a{T.a[i]:<2d}{'*' if T.rnd[i] else ' '} | {q.max():6.1f} {q[0]:6.1f} {q[3]:6.1f} {q[4]:6.1f} {q[2]:6.1f} {q[7]:6.1f} | "+" ".join(f"{H[i,u]:5.1f}" for u in units))
for ep in [3,9,8,11,16,27,29,7]:
    show(ep,215,345)
