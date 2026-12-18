import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=4
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]; W9=base["9.weight"]; b9=base["9.bias"]
F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
pre=F@W7.T+b7
hb=np.maximum(pre,0); nat=hb@(W9[4]-W9[3])+b9[4]-b9[3]
for ep in (7,24):
    rows=np.flatnonzero((T.ep==ep)&(np.abs(T.x.astype(int)-898)<=2))
    print(f"ep {ep}: n at 898 = {len(rows)}")
    for a,b in ((0,30),(len(rows)-30,len(rows))):
        s=rows[max(a,0):b]
        print("  acts", "".join(f"{v:x}" for v in T.a[s])); print("  rnd ", "".join("*" if v else "." for v in T.rnd[s]))
        print("  r   ", r[s]); print("  h349", pre[s,349]); print("  h432", pre[s,432]); print("  nat ", nat[s]); print("  cur ", T.q[s,4]-T.q[s,3])
# distribution of natural contrast vs h349 on the ground at tall pipes, all episodes
m=T.full&((np.abs(T.x.astype(int)-722)<=1)|(np.abs(T.x.astype(int)-898)<=1))&(r==66)
for lo,hi in ((20,23),(23,26),(26,29),(29,32),(32,36),(36,45)):
    mm=m&(pre[:,349]>=lo)&(pre[:,349]<hi)
    if mm.sum(): print(f"h349 in [{lo},{hi}): n={mm.sum():4d} natural Q4-Q3 mean {nat[mm].mean():6.1f} q10 {np.quantile(nat[mm],.1):6.1f} q90 {np.quantile(nat[mm],.9):6.1f}  h432 mean {pre[mm,432].mean():5.1f}")
