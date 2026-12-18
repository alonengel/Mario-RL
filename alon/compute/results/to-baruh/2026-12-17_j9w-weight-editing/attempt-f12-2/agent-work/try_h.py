import sys; sys.path.insert(0,'work')
import numpy as np
from lib import *
np.set_printoptions(precision=1, suppress=True, linewidth=250)
T=Trace(2)
A=[2,4,5,7,9]; N=[0,1,3,6,8,10,11]
q=T.q.copy(); a0=q.argmax(1); V=q.max(1)
isA=np.isin(a0,A)
# urge = best A-action minus best non-A action
urge=q[:,A].max(1)-q[:,N].max(1)
print("greedy A-decisions:", isA.sum(), "of", len(a0))
print("urge quantiles among A-decisions:", np.quantile(urge[isA],[0.05,0.1,0.25,0.5,0.75,0.9]))
# classify A-decisions: jump start (prev action non-A), continuation (prev A)
prevA=np.zeros(T.n,bool); prevA[1:]=np.isin(T.a[:-1],A)&(T.ep[1:]==T.ep[:-1])
start=isA&~prevA; cont=isA&prevA
for name,m in (("start",start),("cont",cont)):
    print(name, m.sum(), "urge quantiles", np.quantile(urge[m],[0.05,0.1,0.25,0.5,0.75,0.9]))
    for c in (2,3,4,5):
        print(f"   handicap {c}: flipped {int((m&(urge<c)).sum())} ({(m&(urge<c)).sum()/m.sum():.2f})")
# the continuation steps by position in the hold (k-th consecutive A step)
k=np.zeros(T.n,int)
for i in range(1,T.n):
    if T.ep[i]==T.ep[i-1] and np.isin(T.a[i-1],A): k[i]=k[i-1]+1
for kk in range(0,8):
    m=isA&(k==kk)&(V>60)
    if m.sum(): print(f" hold position {kk}: n={m.sum()} urge median {np.median(urge[m]):.1f} q10 {np.quantile(urge[m],0.1):.1f} frac<3 {np.mean(urge[m]<3):.2f}")
