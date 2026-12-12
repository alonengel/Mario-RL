"""Where would greedy decisions flip under a candidate network?  python work/flips.py CALL CAND.npz [binwidth]
Uses recorded hidden activations when only layer 9 changed, else recomputes from conv features."""
import sys
import numpy as np
sys.path.insert(0, "work")
from shift_lib import dq_of

call, cand = sys.argv[1], sys.argv[2]
bw = int(sys.argv[3]) if len(sys.argv) > 3 else 100
w = dict(np.load(cand))
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
valid = Fz["valid"]
d1, _ = dq_of(w, Fz["feat"].astype(np.float32))
q = t["q"]; d0 = q[:, 1] - q[:, 0]
xb = t["x_before"]; air = P["air"] & (P["score"] > 0.8)
to0 = valid & (d0 > 0) & (d1 <= 0)
to1 = valid & (d0 <= 0) & (d1 > 0)
print(f"valid {valid.sum()}  jump->stay {to0.sum()}  stay->jump {to1.sum()}   (native jump frac {(d0[valid] > 0).mean():.3f} -> {(d1[valid] > 0).mean():.3f})")
print("  x bin    n  native1   ->stay (walk/air)   ->jump (walk/air)")
for x0 in range(0, int(xb.max()) + 1, bw):
    m = valid & (xb >= x0) & (xb < x0 + bw)
    if m.sum() == 0:
        continue
    print(f"  {x0:5d} {m.sum():4d}   {(d0[m] > 0).sum():4d}      {(to0 & m & ~air).sum():3d} / {(to0 & m & air).sum():3d}          {(to1 & m & ~air).sum():3d} / {(to1 & m & air).sum():3d}")
