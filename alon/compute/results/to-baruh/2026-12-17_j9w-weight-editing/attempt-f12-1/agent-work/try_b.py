import numpy as np, sys
sys.path.insert(0,"work")
from sim9 import *
w = dict(np.load("base.npz")); W9 = w["9.weight"].copy(); b9 = w["9.bias"].copy()
T = load("000")
g, k, c = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
W = W9.copy()
for a_, sgn in ((3,+1),(4,+1),(2,-1)):
    W[a_,349] += g + sgn*(k/2)*c
    W[a_,463] -= sgn*(k/2)
q2, a2 = report(T, W, b9, "g=%.2f k=%.2f c=%.2f"%(g,k,c))
ep, st, x, q, a, rnd, h = [T[k_] for k_ in ("ep","st","x","q","a","rnd","h")]
a0 = q.argmax(1)
M = q.mean(1) > 20
ch = np.flatnonzero((a2!=a0)&M)
print("   M flips by x-bin(50):", dict(zip(*np.unique(x[ch]//50*50, return_counts=True))))
Aset = {2,4,5,7,9}
lost = [i for i in ch if a0[i] in Aset and a2[i] not in Aset]
gain = [i for i in ch if a0[i] not in Aset and a2[i] in Aset]
print("   M flips A->nonA: %d, nonA->A: %d, other %d" % (len(lost), len(gain), len(ch)-len(lost)-len(gain)))
for i in lost[:30]:
    print("      A->nonA ep%2d s%4d x%5d old %d new %d  h349 %.1f h463 %.1f  q4-q3 %.2f" % (ep[i], st[i], x[i], a0[i], a2[i], h[i,349], h[i,463], q[i,4]-q[i,3]))
# static-at-base statistics
prev_same = np.r_[False, (ep[1:]==ep[:-1]) & (x[1:]==x[:-1])]
next_same = np.r_[(ep[1:]==ep[:-1]) & (x[1:]==x[:-1]), False]
for wall in (594, 722, 898):
    for E in range(30):
        m = prev_same & next_same & (ep==E) & (np.abs(x-wall)<=1) & (h[:,463] > 0.75*h[:,349]) & (h[:,349]>8)
        if m.sum() >= 6:
            print("   static wall %d ep %2d n=%3d: new action hist %s" % (wall, E, m.sum(), np.bincount(a2[m], minlength=12)))
if len(sys.argv) > 4:
    for E,s0,s1 in [(3,70,80),(1,80,86),(13,76,84),(18,67,77),(24,83,93),(5,103,112),(22,139,150),(5,134,165),(24,160,208),(18,100,116),(17,300,322),(9,79,90),(20,104,112),(12,212,224),(26,177,190),(2,296,308),(3,108,130)]:
        seq(T, a2, E, s0, s1)
