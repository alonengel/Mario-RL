"""Q vectors and the few active units in the slow / no-scroll regime, by situation."""
import sys
import numpy as np
from lib import load_call, load_w, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=250)
call = int(sys.argv[1])
tr, res = load_call(call)
w = load_w()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
h = tr["hidden"].astype(np.float64)
x = tr["x_before"].astype(int)
q = tr["q"].astype(np.float64)
a = tr["action"]
nact = (h > 0).sum(1)
dx = np.zeros(len(x), int)
for e, sl in episodes(tr):
    dx[sl] = np.append(np.diff(x[sl]), 0)
units = [148, 446, 349, 322, 137, 367, 432, 463, 379, 244, 129, 335]
print("actions:", ACT)
groups = {
    "at pipe2 x=592..594, dx=0": (x >= 592) & (x <= 594) & (dx == 0),
    "at pipe3 x=720..723, dx=0": (x >= 720) & (x <= 723) & (dx == 0),
    "at pipe4 x=895..899, dx=0": (x >= 895) & (x <= 899) & (dx == 0),
    "left edge x=611,612 dx=0": ((x == 611) | (x == 612)) & (dx == 0),
    "x 800..830 dx=0": (x >= 800) & (x <= 830) & (dx == 0),
    "sparse moving left (dx<0, nact<=16)": (dx < 0) & (nact <= 16),
    "sparse moving right (dx>0, nact<=16)": (dx > 0) & (nact <= 16),
    "dense (nact>=30)": nact >= 30,
}
for name, m in groups.items():
    if m.sum() == 0:
        continue
    qm = q[m] - q[m].max(1, keepdims=True)
    print(f"\n== {name}: n={m.sum()}, mean Qmax {q[m].max(1).mean():.2f}, mean #active {nact[m].mean():.1f}")
    print("  chosen:", {ACT[i]: int((a[m] == i).sum()) for i in range(12) if (a[m] == i).sum()})
    print("  mean Q - Qmax:", qm.mean(0))
    print("  sd   Q - Qmax:", qm.std(0))
    print("  units", units)
    print("  mean h      :", h[m][:, units].mean(0))
    print("  sd h        :", h[m][:, units].std(0))
    rest = np.ones(512, bool); rest[units] = False
    print("  sum of h over all other units: mean %.2f, max %.2f" % (h[m][:, rest].sum(1).mean(), h[m][:, rest].sum(1).max()))
print("\ncentered W9 columns of these units:")
W9c = W9 - W9.mean(0, keepdims=True)
for u in units:
    print(u, W9c[:, u], " mean col %.3f" % W9[:, u].mean())
print("b9 centered:", b9 - b9.mean())
