import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
base=dict(np.load("base.npz")); W9=base["9.weight"]; b9=base["9.bias"]
call=int(sys.argv[1]); xb=int(sys.argv[2])
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
h=T.h.copy(); h[:,[177,374,149,16]]=0
qn=h@W9.T+b9; nat=qn[:,4]-qn[:,3]
# takeoffs: r==66 at t (x near xb) and r<=63 at t+1
n=0
for t in range(1,T.n-8):
    if abs(int(T.x[t])-xb)<=3 and r[t]>=65 and 0<=r[t+1]<=r[t]-2 and T.ep[t+8]==T.ep[t]:
        e=min(t+9,T.n)
        print(f"ep {T.ep[t]} st {T.st[t]}: acts {''.join(f'{a:x}' for a in T.a[t-3:e])} | r {r[t-3:e]} | x {T.x[t-3:e]}")
        print(f"      h349 {T.h[t-3:e,349]}")
        print(f"      h379 {T.h[t-3:e,379]}")
        print(f"      natQ4-Q3 {nat[t-3:e]}")
        n+=1
        if n>=int(sys.argv[3]): break
