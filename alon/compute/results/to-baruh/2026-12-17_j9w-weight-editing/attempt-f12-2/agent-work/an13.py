import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=int(sys.argv[1]); ep=int(sys.argv[2]); n=int(sys.argv[3])
T=Trace(call)
units=[349,322,432,122,137,463,148]+[int(u) for u in sys.argv[4:]]
rows=np.flatnonzero(T.ep==ep)[-n:]
print(f"--- call {call} ep {ep}; step x a | maxQ Q3 Q4 Q4-Q3 | "+" ".join(f"h{u}" for u in units))
for i in rows:
    q=T.q[i]
    print(f"{T.st[i]:4d} {T.x[i]:4d} a{T.a[i]:<2d}{'*' if T.rnd[i] else ' '} | {q.max():6.1f} {q[3]:6.1f} {q[4]:6.1f} {q[4]-q[3]:6.1f} | "+" ".join(f"{T.h[i,u]:5.1f}" for u in units))
