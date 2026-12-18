import numpy as np
t = np.load("log/calls/000/trace.npz")
w = dict(np.load("base.npz"))
H = t["hidden"].astype(np.float32); q = t["q"].astype(float)
W9, b9, W7, b7 = w["9.weight"], w["9.bias"], w["7.weight"], w["7.bias"]
act = (H > 0).mean(0)
live = np.flatnonzero(act > 0)
print("live units:", len(live))
maxq = q.max(1); healthy = maxq > 30; hopeless = maxq < 10
np.set_printoptions(precision=2, suppress=True, linewidth=220)
print(" unit  act%  meanH(healthy) meanH(hopeless)  b7     W9 column (12 actions), centered on the mean of the column")
for u in live:
    col = W9[:, u]
    print(f"u{u:3d} {100*act[u]:5.1f} {H[healthy, u].mean():8.2f} {H[hopeless, u].mean():8.2f}   {b7[u]:6.2f} mean {col.mean():6.3f} | " + " ".join(f"{v:6.3f}" for v in col - col.mean()))
dead = np.flatnonzero(act == 0)
print("dead units:", len(dead), " b7 of dead: min/mean/max", b7[dead].min(), b7[dead].mean(), b7[dead].max())
print("W9 col norm dead mean", np.linalg.norm(W9[:, dead], axis=0).mean(), "live mean", np.linalg.norm(W9[:, live], axis=0).mean())
print("W7 row norm dead mean", np.linalg.norm(W7[dead], axis=1).mean(), "live mean", np.linalg.norm(W7[live], axis=1).mean())
