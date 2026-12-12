"""Where are given hidden units of a candidate network active on a recorded call, and what do they flip?
python work/unit_where.py CALL CAND.npz u1 u2 ..."""
import sys
import numpy as np
sys.path.insert(0, "work")
from shift_lib import dq_of
call, cand = sys.argv[1], sys.argv[2]
units = [int(v) for v in sys.argv[3:]]
w = dict(np.load(cand))
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
valid = Fz["valid"]
f = Fz["feat"].astype(np.float32)
d1, h1 = dq_of(w, f)
q = t["q"]; d0 = q[:, 1] - q[:, 0]
xb = t["x_before"]
for u in units:
    d9 = w["9.weight"][1, u] - w["9.weight"][0, u]
    a = h1[:, u]
    on = valid & (a > 0.02)
    c = d9 * a
    # flips attributable to this unit alone
    alone = d0 + c
    flip = on & ((d0 > 0) != (alone > 0))
    print(f"unit {u}: d9 {d9:.2f}; active on {on.sum()} frames; contribution when active: q10 {np.quantile(c[on], .1):.2f} q50 {np.quantile(c[on], .5):.2f} q90 {np.quantile(c[on], .9):.2f};"
          f" native dq>0 on {(d0[on] > 0).sum()} of them; flips {flip.sum()}; native dq of frames that stay jump: "
          + (f"min {d0[on & (alone > 0)].min():.2f} median {np.median(d0[on & (alone > 0)]):.2f} (n {(on & (alone > 0)).sum()})" if (on & (alone > 0)).any() else "none"))
    xs, cnt = np.unique(xb[on] // 20 * 20, return_counts=True)
    print("   x of activity: " + " ".join(f"{x}:{n}" for x, n in zip(xs, cnt)))
    xs, cnt = np.unique(xb[flip] // 20 * 20, return_counts=True)
    print("   x of flips   : " + " ".join(f"{x}:{n}" for x, n in zip(xs, cnt)))
tot = valid & ((d0 > 0) != (d1 > 0))
print("all flips (whole candidate):", tot.sum(), "to stay", (tot & (d1 <= 0)).sum(), "to jump", (tot & (d1 > 0)).sum())
