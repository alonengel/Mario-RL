"""Basic look at 9.bias, W9 rows and the trace (action-prior analyst)."""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
np.set_printoptions(precision=3, suppress=True, linewidth=180)
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
w = dict(np.load(ROOT / "base.npz"))
W9, b9 = w["9.weight"], w["9.bias"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
for k in t.files:
    print(k, t[k].shape, t[k].dtype)
H = t["hidden"].astype(np.float32)
q = t["q"]
print("9.bias:")
for a in range(12):
    print(f"  {a:2d} {NAMES[a]:6s} b9={b9[a]: .4f}  b9-b9[R+A+B]={b9[a]-b9[4]: .4f}  |W9|={np.linalg.norm(W9[a]):.3f}")
active = (H > 0).any(0)
print("active units:", active.sum())
Wa = W9[:, active]
print("W9 restricted to active units: per-action mean over units of W9 (row mean) =", Wa.mean(1))
# mean hidden over all states and its contribution
mH = H.mean(0)
contrib = W9 @ mH
print("mean contribution of hidden to Q (all states):", contrib)
# check recompute Q
Qr = H @ W9.T + b9
print("max |Qrecomp - q| =", np.abs(Qr - q).max())
# common-mode: mean over actions of W9
cm = W9.mean(0)
dev = W9 - cm
print("norm of common mode over active:", np.linalg.norm(cm[active]), " norm of deviations per action:", np.linalg.norm(dev[:, active], axis=1))
C = np.corrcoef(W9[:, active])
print("corr W9 rows over active units:\n", C)
