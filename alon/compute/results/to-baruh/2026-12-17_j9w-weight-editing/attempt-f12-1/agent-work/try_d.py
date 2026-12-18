import numpy as np, sys
sys.path.insert(0,"work")
from sim9 import *
w = dict(np.load("base.npz")); W9 = w["9.weight"].copy(); b9 = w["9.bias"].copy()
T = load("000")
g, k, c = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
def make(W9, g, k, c):
    W = W9.copy()
    for a_ in (1,3,4):
        W[a_,349] += g + (k/2)*c
        W[a_,463] -= (k/2)
    W[2,349] += g - (k/2)*c
    W[2,463] += (k/2)
    return W
W = make(W9, g, k, c)
q2, a2, a0 = report(T, W, b9, W9, b9, "v5 g=%.2f k=%.2f c=%.2f"%(g,k,c), verbose=len(sys.argv)>4)
ep, st, x, h = T["ep"], T["st"], T["x"], T["h"]
prev_same = np.r_[False, (ep[1:]==ep[:-1]) & (x[1:]==x[:-1])]
next_same = np.r_[(ep[1:]==ep[:-1]) & (x[1:]==x[:-1]), False]
for wall in (434, 594, 722, 898):
    for E in range(30):
        m = prev_same & next_same & (ep==E) & (np.abs(x-wall)<=1) & (h[:,463] > 10) & (T["q"].mean(1) < 8)
        if m.sum() >= 5:
            print("   static wall %d ep %2d n=%3d: new action hist %s" % (wall, E, m.sum(), np.bincount(a2[m], minlength=12)))
if len(sys.argv) > 4:
    for E,s0,s1 in SEQS: seq(T, a2, E, s0, s1)
