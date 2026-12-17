"""Where does STUCK fire while scrolling? Old-row noise of unit 255 in stuck states (for a rescaled variant)."""
import numpy as np
from deteval import data

d = data()
F = d["feat"].astype(np.float32)
W7 = d["W7"]
x, sx, camv, pdist, ph, ep, st = d["x_before"], d["sx"], d["camv"], d["pipe_dist"], d["pipe_h"], d["episode"], d["step"]
h = np.load(__import__("common").ME / "h_stuck.npy")
m = (h > 0.5) & (camv >= 12)
print("STUCK on while scrolling: n =", m.sum())
for i in np.flatnonzero(m):
    print(f"   ep {ep[i]} step {st[i]} x {x[i]} sx {sx[i]:.0f} camv {camv[i]:.0f} pipe_dist {pdist[i]} (h={h[i]:.2f})")
old = F @ W7[255]
for name, mm in [("pinned", sx <= 6), ("static & S3-on", (camv == 0) & (h > 0.5)), ("all", np.ones(len(x), bool))]:
    print(f"old-row contribution of unit 255 in {name}: mean {old[mm].mean():+.2f} std {old[mm].std():.2f} min {old[mm].min():+.2f} max {old[mm].max():+.2f}")
S3 = F[:, 2538] + F[:, 2530] + F[:, 1214]
for k in (1.0, 0.5):
    b = -(12.96 * k - 0.96)
    hk = np.maximum(k * S3 + old + b, 0)
    on = hk > 0.5 * k
    print(f"scale k={k}: bias {b:.2f}, W9 {2.0 / k:.1f}: fires pinned {on[sx <= 6].mean():.3f}, scrolling {on[camv >= 12].mean():.3f}; Q push (h*W9) pinned mean {(hk[sx <= 6] * 2.0 / k).mean():.2f}")
