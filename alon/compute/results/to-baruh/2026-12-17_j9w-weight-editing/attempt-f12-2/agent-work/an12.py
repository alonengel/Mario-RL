import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(0)
pre=np.load("work/pre_000.npy")
V=T.q.max(1); full=T.full
S=pre[:,122]+pre[:,432]
S[~full]=-99
for th in [15,20,24,28]:
    m=S>th
    print(f"S>{th}: n={m.sum()}  by V bins:", [int((m&(V>=lo)&(V<hi)).sum()) for lo,hi in [(-100,6),(6,20),(20,40),(40,70),(70,300)]])
idx=np.flatnonzero(S>12)
runs=[]; cur=[idx[0]]
for i in idx[1:]:
    if i-cur[-1]<=2 and T.ep[i]==T.ep[cur[-1]]: cur.append(i)
    else: runs.append(cur); cur=[i]
runs.append(cur)
print("runs S>12:", len(runs))
for r in runs:
    e=T.ep[r[0]]
    a=max(r[0]-1, T.first[e]+3); b=min(r[-1]+2, T.last[e])
    died = (T.last[e]-r[-1])<=3 and T.result['episodes'][e]['end']=='died'
    q=T.q[a:b+1]
    top_other=np.delete(q,[3,4],axis=1).max(1)
    print(f"ep {e} steps {T.st[a]}-{T.st[b]} x {T.x[a]}-{T.x[b]} {'DIED' if died else ''}")
    print("   S    :", S[a:b+1])
    print("   p122 :", pre[a:b+1,122])
    print("   p432 :", pre[a:b+1,432])
    print("   p349 :", pre[a:b+1,349])
    print("   V    :", V[a:b+1])
    print("   act  :", T.a[a:b+1])
    print("   Q4-Q3:", q[:,4]-q[:,3])
    print("   topOther-Q3:", top_other-q[:,3], " topOther-Q4:", top_other-q[:,4])
