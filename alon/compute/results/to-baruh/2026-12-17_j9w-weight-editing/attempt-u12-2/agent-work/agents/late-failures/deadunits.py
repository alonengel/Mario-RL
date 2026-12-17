"""List some dead hidden units (never active in call 000) with their bias, W7 row norm, W9 column norm,
and max pre-activation over all recorded states (from cached features)."""
import numpy as np

from common import load

d = load(feat=True)
H = d["H"]
w = d["w"]
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
dead = np.flatnonzero((H > 0).sum(0) == 0)
print("dead units:", len(dead))
f = d["feat"]
pre = np.zeros((f.shape[0], len(dead)), np.float32)
for s in range(0, f.shape[0], 2048):
    pre[s:s + 2048] = f[s:s + 2048].astype(np.float32) @ W7[dead].T + b7[dead]
mx = pre.max(0)
order = np.argsort(mx)
print("most deeply dead (max pre-activation lowest): unit b7 |W7| |W9col| maxpre")
for k in order[:10]:
    h = dead[k]
    print(f"  {h:3d} {b7[h]:7.3f} {np.linalg.norm(W7[h]):6.3f} {np.linalg.norm(W9[:, h]):6.3f} {mx[k]:8.2f}")
print("least dead (closest to activating):")
for k in order[::-1][:5]:
    h = dead[k]
    print(f"  {h:3d} {b7[h]:7.3f} {np.linalg.norm(W7[h]):6.3f} {np.linalg.norm(W9[:, h]):6.3f} {mx[k]:8.2f}")
print("W7 row norm of dead units: median %.3f; of 349: %.3f" % (np.median(np.linalg.norm(W7[dead], axis=1)), np.linalg.norm(W7[349])))
