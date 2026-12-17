"""Hidden-unit statistics on a call's trace."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t = np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")
w = dict(np.load(ROOT / "base.npz"))
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
H = t["hidden"].astype(np.float32)
q, x, ep, act, rnd = t["q"], t["x_before"], t["episode"], t["action"], t["random"]
active = (H > 0).mean(0)
print("units never active:", int((active == 0).sum()), " active <1%:", int((active < 0.01).sum()),
      " active >50%:", int((active > 0.5).sum()))
rn = np.linalg.norm(W7, axis=1)
big = np.argsort(-rn)[:8]
print("largest 7.weight rows:", [(int(h), round(float(rn[h]), 2), round(float(active[h]), 3), round(float(H[:, h].mean()), 2)) for h in big])
print("hidden activation scale: mean %.3f, mean of nonzero %.3f, max %.2f" % (H.mean(), H[H > 0].mean(), H.max()))
# contribution of each unit to Q differences: W9[a]-W9[b]
stuck = q.max(1) < 5
normal = q.max(1) > 40
print("states: stuck(Qmax<5)=%d normal(Qmax>40)=%d" % (stuck.sum(), normal.sum()))
ms, mn = H[stuck].mean(0), H[normal].mean(0)
order = np.argsort(-(ms - mn))
print("units more active in stuck states (unit, mean stuck, mean normal, frac active stuck, frac active normal):")
for h in order[:20]:
    print(f"  {h:3d} {ms[h]:7.3f} {mn[h]:7.3f} {(H[stuck, h] > 0).mean():.2f} {(H[normal, h] > 0).mean():.2f}  W9[R+A+B]-W9[A]={W9[4, h]-W9[5, h]: .3f} W9[R+A+B]-W9[L+A+B]={W9[4, h]-W9[9, h]: .3f}")
# total Q contribution in stuck states
print("mean Q in stuck states per action:", {NAMES[a]: round(float(q[stuck, a].mean()), 3) for a in range(12)})
print("greedy action counts in stuck states:", {NAMES[a]: int(((act == a) & stuck & ~rnd).sum()) for a in range(12) if ((act == a) & stuck & ~rnd).sum()})
# decomposition of Q differences in stuck states: bias part + hidden part
for a2 in (5, 9, 11, 2):
    d_b = b9[4] - b9[a2]
    d_h = (H[stuck] @ (W9[4] - W9[a2]))
    print(f"stuck: Q[R+A+B]-Q[{NAMES[a2]}] = bias {d_b:.3f} + hidden mean {d_h.mean():.3f} (min {d_h.min():.3f}, p90 {np.percentile(d_h, 90):.3f})")
