"""The 'silent' states: few hidden units on. What decides the action there? (baseline trace)"""
import numpy as np

from feat import labels
from lib import ACT, load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
w = dict(np.load("base.npz"))
W8, b8 = w["8.weight"], w["8.bias"]
L = labels(t)
h, q, a = t["hidden"], t["q"], t["action"]
non = (h > 0.05).sum(1)
dead = non <= 4
print("silent states (<=4 units on):", dead.sum(), "of", len(h), " by episode:", np.bincount(t["episode"][dead], minlength=30))
print("actions the policy wants in silent states:", np.bincount(q[dead].argmax(1), minlength=12))
print("8.bias:", b8)
print("mean q in silent states:", q[dead].mean(0))
print("mean (q - bias) in silent states:", (q[dead] - b8).mean(0))
# which units are on in silent states
cnt = (h[dead] > 0.05).sum(0)
for u in np.argsort(-cnt)[:8]:
    print(f"unit {u}: on in {cnt[u]} silent states, mean act there {h[dead, u].mean():.2f}; on in {np.mean(h[~dead, u] > 0.05):.2f} of the other states (mean {h[~dead, u].mean():.2f});  W8 {W8[:, u]}")
RT = [1, 2, 3, 4]
qd = q[dead]
best_right = np.array(RT)[qd[:, RT].argmax(1)]
print("best right-moving action in silent states:", np.bincount(best_right, minlength=5)[1:], "(R, R+A, R+B, R+A+B)")
print("margin best overall - best right, percentiles [50,75,90,95,99,100]:", np.percentile(qd.max(1) - qd[:, RT].max(1), [50, 75, 90, 95, 99, 100]))
print("margin best overall - q[R+A], pct:", np.percentile(qd.max(1) - qd[:, 2], [50, 75, 90, 95, 99, 100]))
print("margin best overall - q[R+A+B], pct:", np.percentile(qd.max(1) - qd[:, 4], [50, 75, 90, 95, 99, 100]))
# semi-silent
for lo, hi in ((5, 20), (20, 40), (40, 200)):
    m = (non >= lo) & (non < hi)
    qq = q[m]
    print(f"#on [{lo},{hi}) n={m.sum()}: policy action hist {np.bincount(qq.argmax(1), minlength=12)}  best - best right pct[50,75,90,95]: {np.percentile(qq.max(1) - qq[:, RT].max(1), [50, 75, 90, 95])}"
          f"  best - q[R+A+B]: {np.percentile(qq.max(1) - qq[:, 4], [50, 75, 90, 95])}  best - best of (R+A, R+A+B): {np.percentile(qq.max(1) - qq[:, [2, 4]].max(1), [50, 75, 90, 95])}")
