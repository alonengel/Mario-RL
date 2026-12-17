"""Selectivity of single units and unit sums for stuck vs normal/intermediate states."""
import numpy as np
from common import load, NAMES

d = load()
H, q, x, ep, step, act = d["H"], d["q"], d["x"], d["ep"], d["step"], d["act"]
mq = q.max(1)
cls = np.where(mq < 5, 0, np.where(mq <= 40, 1, 2))
g = q.argmax(1)
sets = {"349": [349], "322": [322], "367": [367], "379": [379], "432": [432],
        "349+367": [349, 367], "349+379": [349, 379], "322+349+367+379": [322, 349, 367, 379],
        "322+349+367+379+432": [322, 349, 367, 379, 432]}
for nm, U in sets.items():
    S = H[:, U].sum(1)
    st, it, no = S[cls == 0], S[cls == 1], S[cls == 2]
    print(f"{nm:22s} stuck p1 {np.percentile(st,1):6.1f} p10 {np.percentile(st,10):6.1f} med {np.median(st):6.1f} | "
          f"inter med {np.median(it):5.1f} p90 {np.percentile(it,90):5.1f} | normal p90 {np.percentile(no,90):5.1f} p99 {np.percentile(no,99):5.1f} "
          f"p99.9 {np.percentile(no,99.9):5.1f} max {no.max():5.1f}  n_normal>stuck_p10: {(no > np.percentile(st,10)).sum()}")

U = [322, 349, 367, 379]
S = H[:, U].sum(1)
print("\nnormal states with the largest S=322+349+367+379:")
nm = np.flatnonzero(cls == 2)
for i in nm[np.argsort(-S[nm])][:25]:
    o = np.argsort(-q[i])
    print(f"  ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} S {S[i]:5.1f} maxQ {mq[i]:6.1f} greedy {NAMES[g[i]]:6s} "
          f"2nd {NAMES[o[1]]:6s} gap {q[i, o[0]] - q[i, o[1]]:.2f}  Q[R+A] gap {mq[i]-q[i,2]:.2f} Q[R+A+B] gap {mq[i]-q[i,4]:.2f}")
print("\nintermediate states: S distribution by x")
for lo, hi in [(0, 400), (400, 480), (480, 600), (600, 700), (700, 726), (726, 800), (800, 900), (900, 3300)]:
    m = (cls == 1) & (x >= lo) & (x < hi)
    if m.sum():
        print(f"  x {lo}-{hi}: n={m.sum():3d} S med {np.median(S[m]):5.1f} p10 {np.percentile(S[m],10):5.1f} p90 {np.percentile(S[m],90):5.1f}"
              f"  greedy: {dict((NAMES[a], int(c)) for a, c in enumerate(np.bincount(g[m], minlength=12)) if c)}")
# relation of S with maxQ: binned
print("\nS vs maxQ bins (all states):")
for lo, hi in [(-10, 1), (1, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 80), (80, 200)]:
    m = (mq >= lo) & (mq < hi)
    if m.sum():
        print(f"  maxQ {lo:4d}-{hi:4d}: n={m.sum():5d} S p10 {np.percentile(S[m],10):5.1f} med {np.median(S[m]):5.1f} p90 {np.percentile(S[m],90):5.1f}")
