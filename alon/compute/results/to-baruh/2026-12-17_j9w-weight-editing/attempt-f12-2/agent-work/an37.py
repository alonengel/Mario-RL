import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]
for call in (0,4):
    T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
    F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    p122=F@W7[122]+b7[122]; p432=F@W7[432]+b7[432]
    U=p122-p432; U[~T.full]=-99
    print(f"call {call}: U=pre122-pre432 quantiles", np.quantile(U[T.full],[0.5,0.9,0.99,0.999,1]))
    idx=np.flatnonzero(U>24)
    runs=[]; cur=[idx[0]]
    for i in idx[1:]:
        if i-cur[-1]<=2 and T.ep[i]==T.ep[cur[-1]]: cur.append(i)
        else: runs.append(cur); cur=[i]
    runs.append(cur)
    print(" runs with U>24:", len(runs))
    for rr in runs:
        e=T.ep[rr[0]]; a=max(rr[0]-2,T.first[e]+3); b=min(rr[-1]+2,T.last[e])
        died=(T.last[e]-rr[-1])<=3
        print(f"  ep {e} st {T.st[a]}-{T.st[b]} x {T.x[a]}-{T.x[b]} {'DIED' if died else ''} acts {T.a[a:b+1]} r {r[a:b+1]}")
        print(f"       U {U[a:b+1]}  p122 {p122[a:b+1]}  Q4-Q3 {T.q[a:b+1,4]-T.q[a:b+1,3]}  Q2-Q4 {T.q[a:b+1,2]-T.q[a:b+1,4]}")
