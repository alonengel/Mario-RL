import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=5
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]; W9=base["9.weight"]
F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
pre=F@W7.T+b7
print("x:act/r(urge)[h349]")
for ep in range(30):
    e=T.result['episodes'][ep]
    rows=np.flatnonzero((T.ep==ep)&(T.x>=590)&(T.x<=712))
    if len(rows)<3: continue
    # last pass: take the final 16 rows in this window
    rows=rows[-17:]
    print(f"ep {ep:2d} max {e['max_x']:4d} | "+" ".join(f"{T.x[i]}:{T.a[i]}{'*' if T.rnd[i] else ''}/r{r[i]}({T.q[i,4]-T.q[i,3]:+.0f})[{max(pre[i,349],0):.0f}]" for i in rows))
