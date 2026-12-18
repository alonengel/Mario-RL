import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
H=T.h; V=T.q.max(1)
U=int(sys.argv[1]); thr=float(sys.argv[2])
m=(H[:,U]>thr)
idx=np.flatnonzero(m)
print(f"n states h{U}>{thr}:", len(idx))
runs=[]; cur=[idx[0]]
for i in idx[1:]:
    if i-cur[-1]<=2 and T.ep[i]==T.ep[cur[-1]]: cur.append(i)
    else: runs.append(cur); cur=[i]
runs.append(cur)
print("runs:", len(runs))
for r in runs[:int(sys.argv[3]) if len(sys.argv)>3 else 60]:
    e=T.ep[r[0]]
    a=max(r[0]-2, T.first[e]); b=min(r[-1]+3, T.last[e])
    died = (T.last[e]-r[-1])<=3 and T.result['episodes'][e]['end']=='died'
    print(f"ep {e} steps {T.st[a]}-{T.st[b]} x {T.x[a]}-{T.x[b]} {'DIED' if died else ''}")
    print(f"   h{U}:", H[a:b+1,U])
    print("   h432:", H[a:b+1,432])
    print("   V   :", V[a:b+1])
    print("   act :", T.a[a:b+1])
