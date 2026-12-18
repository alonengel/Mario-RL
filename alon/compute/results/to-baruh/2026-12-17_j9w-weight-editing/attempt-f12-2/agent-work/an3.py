import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
w=dict(np.load("base.npz"))
W9=w["9.weight"]; b9=w["9.bias"]
H=T.h
act_units=np.flatnonzero((H>0).mean(0)>0)
print("active units:", act_units, len(act_units))
units=[322,349,432,137,463,244,148]
def show(ep, s0, s1):
    rows=np.flatnonzero((T.ep==ep)&(T.st>=s0)&(T.st<=s1))
    print(f"--- ep {ep} steps {s0}-{s1}; cols: step x a | maxQ Q3 Q4 Q2 | "+" ".join(f"h{u}" for u in units))
    for i in rows:
        print(f"{T.st[i]:4d} {T.x[i]:4d} a{T.a[i]:<2d}{'*' if T.rnd[i] else ' '} | {T.q[i].max():6.1f} {T.q[i,3]:6.1f} {T.q[i,4]:6.1f} {T.q[i,2]:6.1f} | "+" ".join(f"{H[i,u]:5.1f}" for u in units))
show(2,82,100)
show(0,40,49)
show(5,100,132)
show(5,150,165)
show(3,1000,1012)
