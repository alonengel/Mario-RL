import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
T=Trace(int(sys.argv[1])); x0=int(sys.argv[2]); x1=int(sys.argv[3])
for ep in range(30):
    rows=np.flatnonzero((T.ep==ep)&(T.x>=x0)&(T.x<=x1))
    if len(rows)<3: continue
    e=T.result['episodes'][ep]
    print(f"ep {ep:2d} max {e['max_x']:4d} | "+' '.join(f"{T.x[i]}:{T.a[i]}{'*' if T.rnd[i] else ''}({T.q[i,4]-T.q[i,3]:+.0f})" for i in rows[:22]))
