import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W9=base["9.weight"]; b9=base["9.bias"]
T=Trace(2); Y=np.load("work/y_002.npy"); r=Y[:,0]
dy=np.zeros(T.n,int); dy[1:]=r[1:]-r[:-1]
h=T.h.copy(); h[:,[177,374,149,16]]=0
qn=h@W9.T+b9; nat=qn[:,4]-qn[:,3]
cur=T.q[:,4]-T.q[:,3]
print("pipe-2 base sequences (x=594): action, state, h349, current Q4-Q3 (with step-2 circuits)")
for ep in (6,21,22,26,12,17,2,10,20):
    sel=np.flatnonzero((T.ep==ep)&(np.abs(T.x.astype(int)-594)<=1)&(T.h[:,349]>3))[:9]
    if len(sel)==0: continue
    print(f" ep {ep}: acts {''.join(f'{a:x}' for a in T.a[sel])} r {''.join('g' if r[i]==66 else ('^' if dy[i]<=-2 else ('v' if dy[i]>=2 else '-')) for i in sel)} h349 {T.h[sel,349]} cur {cur[sel]}")
print("tall rising states (x=722/898): h349, natural, current contrast")
m=((np.abs(T.x.astype(int)-722)<=1)|(np.abs(T.x.astype(int)-898)<=1))&(dy<=-2)&(T.h[:,349]>3)
for i in np.flatnonzero(m): print(f"   ep {T.ep[i]} st {T.st[i]} a{T.a[i]} r {r[i]} h349 {T.h[i,349]:.1f} nat {nat[i]:.1f} cur {cur[i]:.1f}")
