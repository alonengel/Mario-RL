"""Design of edit 1: unit 487 (on when the rest of the hidden layer is silent) gets a 'right + jump' output."""
import numpy as np

from feat import labels
from lib import load
from sim import report

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
L = labels(t)
a487 = h[:, 487]
silent = non <= 4
m = silent & (a487 > 0.05)
print("silent states with 487 on:", m.sum(), " activation pct [1,5,25,50,75,95]:", np.percentile(a487[m], [1, 5, 25, 50, 75, 95]))
need = (q[m].max(1) - q[m][:, 4]) / a487[m]   # extra weight on R+A+B needed to make it the best action
print("extra W8[R+A+B, 487] needed to win, pct [50,75,90,95,99,100]:", np.percentile(need, [50, 75, 90, 95, 99, 100]))
m2 = silent & (a487 <= 0.05)
print("silent states with 487 off:", m2.sum(), " Mario col hist:", np.bincount(np.clip(L["col"][m2], 0, 15), minlength=10)[:10])
print("   best - q[R+A+B] there, pct [50,75,90,95,99,100]:", np.percentile(q[m2].max(1) - q[m2][:, 4], [50, 75, 90, 95, 99, 100]))
print("   policy action there:", np.bincount(q[m2].argmax(1), minlength=12))

w = dict(np.load("base.npz"))
for d in (0.15, 0.25, 0.4):
    w1 = {k: v.copy() for k, v in w.items()}
    w1["8.weight"][4, 487] += np.float32(d)          # R+A+B
    w1["8.weight"][2, 487] += np.float32(d * 0.6)    # R+A
    w1["8.weight"][3, 487] += np.float32(d * 0.6)    # R+B
    w1["8.weight"][1, 487] += np.float32(d * 0.3)    # R
    print(f"\n=== d = {d}")
    report(w1)
