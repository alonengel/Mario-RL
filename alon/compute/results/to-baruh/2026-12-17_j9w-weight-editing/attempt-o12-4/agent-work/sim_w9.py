import sys, json
import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load("base.npz")); W9, b9 = w["9.weight"].copy(), w["9.bias"].copy()
names = ["NOOP","R","R+A","R+B","RAB","A","L","L+A","L+B","LAB","D","U"]
q0 = H @ W9.T + b9
maxq = q0.max(1)
low = maxq < 5
gap = q0.max(1) - q0[:, 4]
print("stuck states: max(Q)-Q[RAB] pct 50/90/99/max:", np.round(np.percentile(gap[low], [50, 90, 99, 100]), 2))
print("ratio gap/h349 in stuck states pct 50/90/99:", np.round(np.percentile(gap[low] / np.maximum(H[low, 349], 1e-3), [50, 90, 99]), 3))
def sim(edits, label):
    W = W9.copy(); b = b9.copy()
    for (a, u, d) in edits:
        if u is None: b[a] += d
        else: W[a, u] += d
    q1 = H @ W.T + b
    g0, g1 = q0.argmax(1), q1.argmax(1)
    print(f"== {label}: changed {np.mean(g0 != g1)*100:.1f}%")
    for lo, hi in [(-100, 5), (5, 20), (20, 50), (50, 80), (80, 200)]:
        m = (maxq >= lo) & (maxq < hi)
        h = np.bincount(g1[m], minlength=12); top = np.argsort(-h)[:5]
        print(f"  maxQ[{lo},{hi}) n={m.sum():5d} changed {np.mean(g0[m] != g1[m])*100:5.1f}%  new: " + ", ".join(f"{names[a]}:{h[a]}" for a in top))
    return q1
for al in [0.3, 0.5, 0.7]:
    sim([(4, 349, al)], f"W9[RAB,349] += {al}")
