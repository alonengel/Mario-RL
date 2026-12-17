import sys
import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
def show(dv, label):
    q2 = q + dv[None, :]
    g0, g1 = q.argmax(1), q2.argmax(1)
    maxq = q.max(1)
    print(f"== {label}: changed {np.mean(g0 != g1)*100:.1f}%")
    for lo, hi in [(-100, 5), (5, 50), (50, 200)]:
        m = (maxq >= lo) & (maxq < hi)
        h = np.bincount(g1[m], minlength=12); top = np.argsort(-h)[:7]
        print(f"  maxQ[{lo},{hi}) changed {np.mean(g0[m] != g1[m])*100:5.1f}%  new: " + ", ".join(f"{names[a]}:{h[a]}" for a in top))
    return g1
for DA in [1.0, 2.0]:
    dv = np.zeros(12, np.float32); dv[[2, 4, 5, 7, 9]] -= DA; dv[[10, 11]] -= 5
    show(dv, f"A-actions -{DA}, U/D -5")
dv = np.zeros(12, np.float32); dv[[10, 11]] -= 5
show(dv, "U/D -5 only")
