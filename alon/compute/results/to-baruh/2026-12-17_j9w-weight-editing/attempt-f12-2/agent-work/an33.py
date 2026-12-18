import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=3
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
pre=F@W7.T+b7
print("x:act/r  [h429 h322 urge]")
for ep in range(30):
    e=T.result['episodes'][ep]
    rows=np.flatnonzero((T.ep==ep)&(T.x>=636)&(T.x<=712))
    if len(rows)==0: continue
    # first pass only: stop when x decreases a lot or after 9 rows
    rows=rows[:9]
    print(f"ep {ep:2d} max {e['max_x']:4d} | "+" ".join(f"{T.x[i]}:{T.a[i]}{'*' if T.rnd[i] else ''}/r{r[i]}[{max(pre[i,429],0):.0f} {max(pre[i,322],0):.0f} {T.q[i,4]-T.q[i,3]:+.0f}]" for i in rows))
