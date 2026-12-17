"""Hidden-unit statistics for one call: activity in flat states (max Q < 10) vs normal states (max Q > 50)."""
import sys

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=180)
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = np.load(f"<packet>/log/calls/{call:03d}/trace.npz")
w = dict(np.load("<packet>/base.npz"))
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
H = t["hidden"].astype(np.float64)
q = t["q"].astype(np.float64)
qmax = q.max(1)
flat, normal = qmax < 10, qmax > 50
print(f"rows {len(q)} flat {flat.sum()} normal {normal.sum()}")
# check reconstruction
qr = H @ W9.T + b9
print("max |q - (W9 h + b9)| =", np.abs(qr - q).max())
active = H > 0
print("units never active:", int((~active.any(0)).sum()))
print("units active in >50% of rows:", int((active.mean(0) > .5).sum()))
print("mean #active units per row: flat %.1f normal %.1f" % (active[flat].sum(1).mean(), active[normal].sum(1).mean()))
print("mean hidden L1: flat %.2f normal %.2f" % (H[flat].sum(1).mean(), H[normal].sum(1).mean()))
# value direction: mean over actions of W9
v = W9.mean(0)
print("mean-row contribution v.h: flat %.2f normal %.2f" % ((H[flat] @ v).mean(), (H[normal] @ v).mean()))
# per-unit table for units most specific to flat states
mf, mn = H[flat].mean(0), H[normal].mean(0)
pf, pn = active[flat].mean(0), active[normal].mean(0)
spec = mf - mn
order = np.argsort(-spec)
cen = W9 - W9.mean(0, keepdims=True)
print("\nunits most active in flat vs normal: unit meanF meanN pF pN | centered W9 column (per action)")
for u in order[:25]:
    print(f"  {u:3d} {mf[u]:6.2f} {mn[u]:6.2f} {pf[u]:4.2f} {pn[u]:4.2f} | " + " ".join(f"{c:6.3f}" for c in cen[:, u]))
print("\nunits most active in normal vs flat:")
for u in order[::-1][:10]:
    print(f"  {u:3d} {mf[u]:6.2f} {mn[u]:6.2f} {pf[u]:4.2f} {pn[u]:4.2f} | " + " ".join(f"{c:6.3f}" for c in cen[:, u]))
# contribution of each unit to the R+A+B minus best-other gap in flat states
print("\naction order:", " ".join(f"{n:>6s}" for n in NAMES))
print("mean Q - max Q in flat states:  ", " ".join(f"{x:6.2f}" for x in (q[flat] - qmax[flat, None]).mean(0)))
print("mean Q - max Q in normal states:", " ".join(f"{x:6.2f}" for x in (q[normal] - qmax[normal, None]).mean(0)))
