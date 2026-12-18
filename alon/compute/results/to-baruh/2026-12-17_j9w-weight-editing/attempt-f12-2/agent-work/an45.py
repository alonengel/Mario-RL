import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
for call in (5,2,0):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    p122=F@W7[122]+b7[122]; p432=F@W7[432]+b7[432]
    print(f"call {call}:  x:act/r(urge)[pre122 | pre122-pre432]")
    for ep in range(30):
        e=T.result['episodes'][ep]
        if e['max_x']<1500: continue
        rows=np.flatnonzero((T.ep==ep)&(T.x>=1455)&(T.x<=1600))[:18]
        print(f" ep {ep:2d} max {e['max_x']:4d} | "+" ".join(f"{T.x[i]}:{T.a[i]}{'*' if T.rnd[i] else ''}/r{r[i]}({T.q[i,4]-T.q[i,3]:+.0f})[{p122[i]:.0f}|{p122[i]-p432[i]:.0f}]" for i in rows))
