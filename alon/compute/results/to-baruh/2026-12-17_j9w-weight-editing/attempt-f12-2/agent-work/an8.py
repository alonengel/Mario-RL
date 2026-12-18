import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
H=T.h; V=T.q.max(1)
m=(H[:,432]>5)&(H[:,349]<3)
idx=np.flatnonzero(m)
print("n states h432>5 & h349<3:", len(idx))
# group into runs (consecutive rows same episode, allowing gap 1)
runs=[]; cur=[idx[0]]
for i in idx[1:]:
    if i-cur[-1]<=2 and T.ep[i]==T.ep[cur[-1]]: cur.append(i)
    else: runs.append(cur); cur=[i]
runs.append(cur)
print("runs:", len(runs))
for r in runs:
    a=r[0]-2; b=min(r[-1]+3, T.last[T.ep[r[0]]])
    a=max(a, T.first[T.ep[r[0]]])
    died = (T.last[T.ep[r[0]]]-r[-1])<=3 and T.result['episodes'][T.ep[r[0]]]['end']=='died'
    print(f"ep {T.ep[r[0]]} steps {T.st[a]}-{T.st[b]} x {T.x[a]}-{T.x[b]} {'DIED' if died else ''}")
    print("   h432:", H[a:b+1,432])
    print("   h322:", H[a:b+1,322])
    print("   V   :", V[a:b+1])
    print("   act :", T.a[a:b+1], " Q4-Q3:", (T.q[a:b+1,4]-T.q[a:b+1,3]))
