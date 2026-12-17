"""Dead units: confirm they never fire in call 000 and call 001 (recorded hidden), and look at their W7 row norms,
biases and W9 columns (base and try1), to pick the unit to recruit."""
import numpy as np

from auclib import ROOT, load_trace, load_weights

alive = set(np.load(ROOT / "work/alive_units.npy").tolist())
t0, _ = load_trace(0)
t1, _ = load_trace(1)
h0 = t0["hidden"].astype(np.float32)
h1 = t1["hidden"].astype(np.float32)
dead0 = np.flatnonzero(h0.max(0) <= 0)
dead1 = np.flatnonzero(h1.max(0) <= 0)
print(f"never active: call 000 {len(dead0)}, call 001 {len(dead1)}; alive list {len(alive)}")
both = sorted(set(dead0) & set(dead1))
print("dead in both:", len(both))
b = load_weights(ROOT / "base.npz")
w1 = load_weights(ROOT / "work/try1.npz")
W7, b7, W9 = b["7.weight"], b["7.bias"], b["9.weight"]
nrm = np.linalg.norm(W7[both], axis=1)
print("dead-row W7 L2 norm: min %.3f median %.3f max %.3f" % (nrm.min(), np.median(nrm), nrm.max()))
print("dead-row bias: min %.3f median %.3f max %.3f" % (b7[both].min(), np.median(b7[both]), b7[both].max()))
c9 = np.abs(W9[:, both]).sum(0)
print("dead-unit W9 column L1: min %.3f median %.3f max %.3f" % (c9.min(), np.median(c9), c9.max()))
o = np.argsort(nrm)[:8]
for i in o:
    u = both[i]
    print(f"  unit {u:3d}: W7 norm {nrm[i]:.3f} bias {b7[u]:+.3f} W9 col L1 {c9[i]:.3f}  "
          f"try1 col == base col: {bool((w1['9.weight'][:, u] == W9[:, u]).all())}")
# alive-list consistency
print("alive units active in call 001 but not listed:", sorted(set(np.flatnonzero(h1.max(0) > 0)) - alive))
