import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W7=base["7.weight"]; b7=base["7.bias"]; W9=base["9.weight"]
G=[];A=[];Gm=[];Am=[]
import hashlib; seen=set()
for call in (1,2,3,4):
    T=Trace(call)
    try: Y=np.load(f"work/y_{call:03d}.npy")
    except Exception: continue
    r=Y[:,0]
    F=np.load(f"work/feats_{call:03d}.npy").astype(np.float32)
    pre=F@W7.T+b7
    for (x0,x1) in ((1045,1098),(1345,1372)):
        m=T.full&(T.x>=x0)&(T.x<=x1)
        for i in np.flatnonzero(m):
            hsh=hashlib.md5(T.pic[i-3:i+1].tobytes()).digest()
            if hsh in seen: continue
            seen.add(hsh)
            if r[i]==66 and r[i-1]==66: G.append(pre[i]); Gm.append((call,T.ep[i],T.x[i],x0))
            elif 0<=r[i]<=58 and 0<=r[i-1]<=60: A.append(pre[i]); Am.append((call,T.ep[i],T.x[i],x0))
G=np.array(G); A=np.array(A); Gm=np.array(Gm); Am=np.array(Am)
print("ground states", len(G), "(pit1:", (Gm[:,3]==1045).sum(), "pit2:", (Gm[:,3]==1345).sum(), ") air states", len(A), "(pit1:", (Am[:,3]==1045).sum(), "pit2:", (Am[:,3]==1345).sum(),")")
d=(G.mean(0)-A.mean(0))/np.sqrt((G.var(0)+A.var(0))/2+1e-6)
o=np.argsort(-np.abs(d))[:16]
for u in o:
    print(f"  u{u:3d} d'={d[u]:5.2f} ground mean {G[:,u].mean():6.1f} [q05 {np.quantile(G[:,u],.05):6.1f} q95 {np.quantile(G[:,u],.95):6.1f}]  air mean {A[:,u].mean():6.1f} [q05 {np.quantile(A[:,u],.05):6.1f} q95 {np.quantile(A[:,u],.95):6.1f}] | pit1 ground {G[Gm[:,3]==1045,u].mean():6.1f} pit2 ground {G[Gm[:,3]==1345,u].mean() if (Gm[:,3]==1345).any() else float('nan'):6.1f} | W9[4]-W9[3] {W9[4,u]-W9[3,u]:5.2f}")
