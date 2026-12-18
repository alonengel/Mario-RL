import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
call=4
T=Trace(call); Y=np.load(f"work/y_{call:03d}.npy"); r=Y[:,0]
base=dict(np.load("base.npz")); W9=base["9.weight"]; b9=base["9.bias"]
d43=W9[4]-W9[3]
# hop decisions: action 4 chosen (not random) on the ground (r>=65) at x in [1270,1305], prev action non-A
A=[2,4,5,7,9]
hop=[]; nohop=[]
for i in range(1,T.n):
    if T.ep[i]!=T.ep[i-1]: continue
    if 1268<=T.x[i]<=1305 and r[i]>=65:
        if T.a[i] in (4,2,5) and not T.rnd[i] and T.a[i-1] not in A: hop.append(i)
        elif T.a[i] in (3,0,1) and not T.rnd[i]: nohop.append(i)
print("hop decisions:", [(int(T.ep[i]),int(T.x[i]),int(T.a[i])) for i in hop])
print("no-hop decisions:", [(int(T.ep[i]),int(T.x[i]),int(T.a[i])) for i in nohop])
H=T.h.copy(); H[:,[177,374,149,16,109,254,43,482,503,496,220,319,500,311,450,266,138,435,504,151,390]]=0
ch=(H[hop]*d43).mean(0); cn=(H[nohop]*d43).mean(0)
print("mean natural urge: hop", (H[hop]@d43+b9[4]-b9[3]).mean(), "nohop", (H[nohop]@d43+b9[4]-b9[3]).mean())
o=np.argsort(-np.abs(ch-cn))[:14]
print("units with the largest difference in contribution to Q4-Q3 (hop - nohop):")
for u in o: print(f"  h{u:3d} d43 {d43[u]:5.2f}  act hop {H[hop,u].mean():5.1f} nohop {H[nohop,u].mean():5.1f}  contrib hop {ch[u]:5.1f} nohop {cn[u]:5.1f}")
o=np.argsort(-ch)[:10]
print("largest positive contributions at hop decisions:", [(int(u), round(float(ch[u]),1), round(float(H[hop,u].mean()),1)) for u in o])
