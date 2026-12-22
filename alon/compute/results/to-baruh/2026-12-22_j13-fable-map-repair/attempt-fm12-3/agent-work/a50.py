"""Step-2 trace (call 3): Mario column distribution by x zone, held-A deadlocks (same static map repeated with an A action),
and release-unit coverage by column."""
import sys
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 3
t, r = load_trace(call); d = describe_all(t)
x = t["x_before"]; mc = d["mc"]; a = t["action"]
print("Mario col histogram:", np.bincount(mc[mc >= 0], minlength=12))
for z0 in range(0, 3300, 300):
    m = (x >= z0) & (x < z0 + 300) & (mc >= 0)
    if m.sum():
        print(f"  x {z0:4d}-{z0 + 300:4d}: n={int(m.sum()):5d} col share 5:{np.mean(mc[m] == 5):.2f} 6:{np.mean(mc[m] == 6):.2f} 7:{np.mean(mc[m] == 7):.2f} 8:{np.mean(mc[m] == 8):.2f} 9+:{np.mean(mc[m] >= 9):.2f} <5:{np.mean(mc[m] < 5):.2f}")
# held-A deadlocks: runs of >= 5 consecutive decisions, same episode, identical picture, action with A, Mario on ground
J = [2, 4, 5, 7, 9]
ep = t["episode"]; pic = t["picture"]
runs = []
i = 0; n = len(a)
while i < n:
    j = i
    while j + 1 < n and ep[j + 1] == ep[i] and (pic[j + 1] == pic[i]).all():
        j += 1
    if j - i + 1 >= 5:
        acts = a[i:j + 1]
        runs.append((int(ep[i]), int(t["step"][i]), j - i + 1, int(x[i]), int(mc[i]), int(d["mr"][i]), float(np.isin(acts, J).mean()), int(np.bincount(acts).argmax())))
    i = j + 1
print(f"\nruns of >=5 identical maps: {len(runs)}; total decisions {sum(r_[2] for r_ in runs)}")
print(" ep step len x col row fracA mainAction")
for r_ in sorted(runs, key=lambda q: -q[2])[:25]:
    print("  %2d %4d %4d %4d %2d %2d %.2f %s" % (r_[:7] + (ACT[r_[7]],)))
