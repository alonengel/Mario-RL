"""Check a candidate network against the base on all recorded frames of a call.
python work/check_unit.py CALL CAND.npz UNIT
 - activity of hidden unit UNIT by gap position (pit 1 / pit 2 / no gap)
 - how many greedy decisions flip, and where (x histogram)"""
import sys
import numpy as np
sys.path.insert(0, "work")
from shift_lib import dq_of

call, cand, u = sys.argv[1], sys.argv[2], int(sys.argv[3])
w = dict(np.load(cand))
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
Z = np.load(f"work/pit_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
valid = Fz["valid"]
f = Fz["feat"].astype(np.float32)
d1, h1 = dq_of(w, f)
q = t["q"]; d0 = q[:, 1] - q[:, 0]
xb = t["x_before"]
left, width = Z["left"], Z["right"] - Z["left"] + 1
d9 = w["9.weight"][1, u] - w["9.weight"][0, u]
s = h1[:, u]
print(f"unit {u}: d9 {d9:.2f}; active on {(s[valid] > 0).sum()} of {valid.sum()} frames; max {s[valid].max():.2f}")
nogap = valid & (left < 0)
print(f"frames without any gap: {nogap.sum()}, unit active on {(s[nogap] > 0.02).sum()} (max {s[nogap].max():.3f})")
part = valid & (left >= 0) & ~((width >= 8) & (width <= 10)) & ~((width >= 13) & (width <= 15))
print(f"frames with a partial/other gap: {part.sum()}, unit active on {(s[part] > 0.02).sum()} (max {s[part].max():.3f}); x of those: "
      f"{np.unique(xb[part & (s > 0.02)] // 50 * 50, return_counts=True)}")
for (w0, w1, name) in ((8, 10, "pit 1"), (13, 15, "pit 2")):
    ok = valid & (left >= 0) & (width >= w0) & (width <= w1)
    print(f"{name}: unit output (min / mean / max) and its dq contribution, by left edge col of the gap; native dq mean on walk-pose frames")
    for l0 in range(30, 76, 2):
        m = ok & (left >= l0) & (left < l0 + 2)
        if m.sum() < 2:
            continue
        mw = m & ~P["air"]
        print(f"  L {l0:2d}-{l0 + 1:2d} n {m.sum():3d}  {s[m].min():5.2f} {s[m].mean():5.2f} {s[m].max():5.2f}   contrib {d9 * s[m].mean():6.2f}"
              f"   native dq walk: {d0[mw].mean() if mw.any() else float('nan'):6.2f} (n {mw.sum()}, max {d0[mw].max() if mw.any() else float('nan'):5.2f})"
              f"   new dq walk max {d1[mw].max() if mw.any() else float('nan'):6.2f}")
flip = valid & ((d0 > 0) != (d1 > 0))
print("decisions that flip:", flip.sum(), "of", valid.sum(), " to stay:", (flip & (d1 <= 0)).sum(), " to jump:", (flip & (d1 > 0)).sum())
xs, cnt = np.unique(xb[flip] // 20 * 20, return_counts=True)
print("x of flips:", dict(zip(xs.tolist(), cnt.tolist())))
