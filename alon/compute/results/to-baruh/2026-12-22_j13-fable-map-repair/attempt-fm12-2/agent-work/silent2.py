"""Silent states (<= 4 units on) over all recorded calls: which units are on, what do they push for?"""
import numpy as np

from feat import labels
from lib import ACT, load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w = dict(np.load("base.npz"))
W8, b8 = w["8.weight"], w["8.bias"]
H, Q, COL, X, CALL = [], [], [], [], []
for call in (0, 1, 2, 3, 4):
    res, t = load(call)
    L = labels(t)
    H.append(t["hidden"]); COL.append(L["col"]); X.append(t["x_before"]); CALL.append(np.full(len(t["hidden"]), call))
h, col, x, callid = (np.concatenate(v) for v in (H, COL, X, CALL))
q = h @ W8.T + b8          # what the BASE network says in these states
non = (h > 0.05).sum(1)
silent = non <= 4
print("silent states:", silent.sum(), "of", len(h), " by call:", np.bincount(callid[silent]))
cnt = (h[silent] > 0.05).sum(0)
print("units on in silent states (count, mean activation there, on-rate in awake states (>=40 on), mean act there):")
awake = non >= 40
for u in np.argsort(-cnt)[:10]:
    print(f"  unit {u}: {cnt[u]:5d}  act {h[silent, u][h[silent, u] > 0.05].mean():6.2f} | awake on {np.mean(h[awake, u] > 0.05):.2f} act {h[awake, u].mean():.2f} | W8 {W8[:, u]}")
print("bias:", b8)
print("base network's choice in silent states:", np.bincount(q[silent].argmax(1), minlength=12))
for name, m in (("487 on", silent & (h[:, 487] > 0.05)), ("487 off, col 0", silent & (h[:, 487] <= 0.05) & (col == 0)), ("487 off, other", silent & (h[:, 487] <= 0.05) & (col != 0))):
    qq = q[m]
    print(f"{name}: n={m.sum()}  choice {np.bincount(qq.argmax(1), minlength=12)}  best - q[R+A+B] pct[50,90,99,100] {np.percentile(qq.max(1) - qq[:, 4], [50, 90, 99, 100])}")
    if name == "487 on":
        need = (qq.max(1) - qq[:, 4]) / h[m, 487]
        print("     weight on (R+A+B, 487) needed, pct [50,75,90,95,99,100]:", np.percentile(need, [50, 75, 90, 95, 99, 100]))
