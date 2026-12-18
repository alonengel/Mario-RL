import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=3
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
x0,x1=int(sys.argv[1]),int(sys.argv[2])
print("x:act/r(urge)")
for ep in range(30):
    e=T.result['episodes'][ep]
    rows=np.flatnonzero((T.ep==ep)&(T.x>=x0)&(T.x<=x1))
    if len(rows)<3: continue
    rows=rows[:int(sys.argv[3]) if len(sys.argv)>3 else 16]
    print(f"ep {ep:2d} max {e['max_x']:4d} | "+" ".join(f"{T.x[i]}:{T.a[i]}{'*' if T.rnd[i] else ''}/r{r[i]}({T.q[i,4]-T.q[i,3]:+.0f})" for i in rows))
