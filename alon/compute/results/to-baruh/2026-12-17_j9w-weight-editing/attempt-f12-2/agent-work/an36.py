import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=4
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]; W9=base["9.weight"]
F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
pre=F@W7.T+b7
for ep in (3,4,5):
    rows=np.flatnonzero(T.ep==ep)[-9:]
    print(f"ep {ep}: x {T.x[rows]} act {T.a[rows]} r {r[rows]}")
    print("   pre122", pre[rows,122]); print("   pre432", pre[rows,432]); print("   pre322", pre[rows,322])
    # units with largest increase in the last 3 steps vs steps -9..-6
    late=np.maximum(pre[rows[-3:]],0).mean(0); early=np.maximum(pre[rows[:4]],0).mean(0)
    d=late-early; o=np.argsort(-np.abs(d))[:10]
    print("   biggest activation changes (unit: early->late):", ", ".join(f"h{u}: {early[u]:.0f}->{late[u]:.0f}" for u in o))
