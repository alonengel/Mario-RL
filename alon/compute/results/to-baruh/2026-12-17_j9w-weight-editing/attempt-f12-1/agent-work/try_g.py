import numpy as np, sys
sys.path.insert(0,"work")
from sim9 import *
w = dict(np.load("base.npz")); W9 = w["9.weight"].copy(); b9 = w["9.bias"].copy()
A2, K, c = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
def make(W9, A2, K, c):
    W = W9.copy()
    for a_ in (1,2,3,4):
        W[a_,367] += A2
    W[2,463] += K
    W[2,349] -= K*c
    return W
W = make(W9, A2, K, c)
verbose = len(sys.argv)>4
for call in ("000","001"):
    T = load(call)
    q2, a2, a0 = report(T, W, b9, W9, b9, "D' on call %s: A2=%.2f K=%.2f c=%.2f"%(call,A2,K,c), verbose=False)
    ep, st, x, h = T["ep"], T["st"], T["x"], T["h"]
    q0 = h @ W9.T + b9
    Aset = np.isin(a0,[2,4,5,7,9]); nonA = np.isin(a2,[0,1,3,6,8,10,11])
    harm = Aset & nonA & (q0.max(1) > 10)
    print("   A->nonA with prospects (max base Q > 10): %d ; of those with h367==0: %d" % (harm.sum(), (harm & (h[:,367]<0.5)).sum()))
    for i in np.flatnonzero(harm)[:25]:
        print("      ep%2d s%4d x%5d base %d new %d | s %5.1f d %5.1f b %4.1f | q0max %5.1f" % (ep[i], st[i], x[i], a0[i], a2[i], h[i,349], h[i,463], h[i,367], q0[i].max()))
    if call=="000" and verbose:
        for E,s0,s1 in SEQS: seq(T, a2, E, s0, s1)
    if call=="001" and verbose:
        for E,s0,s1 in [(14,300,330),(24,745,775),(9,88,95),(3,58,80),(10,80,106)]: seq(T, a2, E, s0, s1)
