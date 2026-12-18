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
ep=int(sys.argv[1]); xb=int(sys.argv[2])
rows=np.flatnonzero((T.ep==ep)&(np.abs(T.x.astype(int)-xb)<=2))[:int(sys.argv[3])]
print("acts", "".join(f"{v:x}" for v in T.a[rows])); print("rnd ", "".join("*" if v else "." for v in T.rnd[rows]))
print("r   ", r[rows]); print("h349", pre[rows,349]); print("h432", pre[rows,432]); print("nat ", nat[rows]); print("cur ", T.q[rows,4]-T.q[rows,3])
# overall: rising states at tall pipes: level and natural contrast distribution
dy=np.zeros(T.n,int); dy[1:]=r[1:]-r[:-1]
m=T.full&((np.abs(T.x.astype(int)-722)<=2)|(np.abs(T.x.astype(int)-898)<=2))&(dy<=-2)&(pre[:,349]>3)
print("tall rising n",m.sum(),"h349 quantiles",np.quantile(pre[m,349],[.05,.25,.5,.75,.95]),"nat quantiles",np.quantile(nat[m],[.05,.25,.5,.75,.95]))
for lo,hi in ((0,13),(13,17),(17,20.5),(20.5,23.3),(23.3,26),(26,40)):
    mm=m&(pre[:,349]>=lo)&(pre[:,349]<hi)
    if mm.sum(): print(f"  rising with h349 in [{lo},{hi}): n={mm.sum()} nat mean {nat[mm].mean():.1f} q10 {np.quantile(nat[mm],.1):.1f} q90 {np.quantile(nat[mm],.9):.1f} | first-step(r>=62) frac {np.mean(r[mm]>=62):.2f}")
