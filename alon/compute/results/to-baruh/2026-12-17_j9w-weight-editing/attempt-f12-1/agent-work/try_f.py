import numpy as np, sys
sys.path.insert(0,"work")
from sim9 import *
w = dict(np.load("base.npz")); W9 = w["9.weight"].copy(); b9 = w["9.bias"].copy()
T = load("000")
A, K, c = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
def make(W9, A, K, c):
    W = W9.copy()
    for a_ in (1,3,4):
        W[a_,349] += A
    W[2,349] += A - K*c
    W[2,463] += K
    return W
W = make(W9, A, K, c)
verbose = len(sys.argv)>4
q2, a2, a0 = report(T, W, b9, W9, b9, "v7 A=%.2f K=%.2f c=%.2f (B=%.3f)"%(A,K,c,A-K*c), verbose=verbose)
ep, st, x, h = T["ep"], T["st"], T["x"], T["h"]
M = T["q"].mean(1) > 20
ch = np.flatnonzero((a2!=a0)&M)
dal = [i for i in ch if h[i,349] < 0.5]
print("   M flips with h349~0 (463-alone):", len(dal), [(int(ep[i]),int(st[i]),int(x[i]),int(a0[i]),int(a2[i]),round(float(h[i,463]),1)) for i in dal][:30])
prev_same = np.r_[False, (ep[1:]==ep[:-1]) & (x[1:]==x[:-1])]
next_same = np.r_[(ep[1:]==ep[:-1]) & (x[1:]==x[:-1]), False]
for wall in (434, 594, 722, 898):
    for E in range(30):
        m = prev_same & next_same & (ep==E) & (np.abs(x-wall)<=1) & (h[:,463] > 10) & (T["q"].mean(1) < 8)
        if m.sum() >= 5:
            print("   static wall %d ep %2d n=%3d: new action hist %s" % (wall, E, m.sum(), np.bincount(a2[m], minlength=12)))
if verbose:
    for E,s0,s1 in SEQS: seq(T, a2, E, s0, s1)
