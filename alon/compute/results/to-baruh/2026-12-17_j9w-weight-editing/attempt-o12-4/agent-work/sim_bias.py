import sys
import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
A = np.array([2, 4, 5, 7, 9])
def show(delta_vec, label):
    q2 = q + delta_vec[None, :]
    g0, g1 = q.argmax(1), q2.argmax(1)
    maxq = q.max(1)
    print(f"== {label}: changed greedy decisions {np.mean(g0 != g1)*100:.1f}%")
    for lo, hi in [(-100, 5), (5, 50), (50, 200)]:
        m = (maxq >= lo) & (maxq < hi)
        h = np.bincount(g1[m], minlength=12); top = np.argsort(-h)[:6]
        print(f"  maxQ[{lo},{hi}) changed {np.mean(g0[m] != g1[m])*100:5.1f}%  new greedy: " + ", ".join(f"{names[a]}:{h[a]}" for a in top))
d = np.zeros(12, np.float32)
show(d, "none")
for D in [1.0, 2.0]:
    d = np.zeros(12, np.float32); d[A] -= D
    show(d, f"all A-actions -{D}")
d = np.zeros(12, np.float32); d[[5, 7, 9]] -= 2.0; d[[2, 4]] -= 1.0
show(d, "A,L+A,L+A+B -2 ; R+A,R+A+B -1")
