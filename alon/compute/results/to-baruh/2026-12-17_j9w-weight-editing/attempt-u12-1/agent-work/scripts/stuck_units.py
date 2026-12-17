"""Contrast hidden activations between 'stuck' (max Q < 5) and normal (max Q > 50) states."""
import numpy as np
from util import load_call, base, NAMES

np.set_printoptions(precision=3, suppress=True, linewidth=180)
res, tr = load_call(0)
w = base()
W9, b9 = w["9.weight"], w["9.bias"]
H = tr["hidden"].astype(np.float32)
qmax = tr["q"].max(1)
stuck = qmax < 5
normal = qmax > 50
print("stuck rows", stuck.sum(), "normal rows", normal.sum(), "between", (~stuck & ~normal).sum())
xs = tr["x_before"][stuck]
print("x of stuck rows: histogram", np.histogram(xs, bins=[0, 400, 600, 640, 700, 760, 800, 900, 1000, 3200]))
ms, mn = H[stuck].mean(0), H[normal].mean(0)
# contribution to centred Q (Q minus mean over actions) of each unit in each condition
Wc = W9 - W9.mean(0, keepdims=True)
cs = ms[None, :] * Wc  # (12, 512)
print("mean centred Q in stuck states:", (H[stuck] @ Wc.T + (b9 - b9.mean())).mean(0))
print("mean centred Q in normal states:", (H[normal] @ Wc.T + (b9 - b9.mean())).mean(0))
print("centred bias:", b9 - b9.mean())
order = np.argsort(-np.abs(cs).sum(0))[:15]
print("units with the largest centred contribution in stuck states:")
for u in order:
    print(f"  unit {u:3d} mean act stuck {ms[u]:.3f} normal {mn[u]:.3f} | centred contrib", cs[:, u])
act = tr["action"][stuck & ~tr["random"]]
print("policy actions in stuck states:", {NAMES[a]: int(c) for a, c in enumerate(np.bincount(act, minlength=12)) if c})
