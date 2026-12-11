import numpy as np
t = dict(np.load("log/calls/000/trace.npz")); z = np.load("work/feats_000.npz")
idx = z["idx"]; Fe = z["F"].astype(np.float32).reshape(-1, 64, 7, 7)
x = t["x_before"][idx]; ep = t["episode"][idx]; q = t["q"][idx]; dq = q[:, 1] - q[:, 0]
feet = np.load("work/feet_000.npy")[idx]; feet_prev = np.load("work/feet_000.npy")[idx - 1]
c4, c5, c6 = Fe[:, 40, 6, 4], Fe[:, 40, 6, 5], Fe[:, 40, 6, 6]
G = Fe[:, 63, 4, 3] + Fe[:, 63, 4, 4]
B0 = np.maximum(c5 + c4 - 1.5 * c6 - 0.3, 0)
B6 = np.maximum(c5 + c4 - 1.5 * c6 - 0.3 - 6 * G, 0)
m = (x >= 1050) & (x <= 1104) & (feet <= 66) & (dq < 1.0)
print("in-air low-dq decisions near pit 1 (baseline):")
for i in np.flatnonzero(m):
    print(f"  ep {ep[i]:2d} x {x[i]} dq {dq[i]:+.2f} feet {feet[i]:.0f} (prev {feet_prev[i]:.0f})  c4 {c4[i]:.2f} c5 {c5[i]:.2f} c6 {c6[i]:.2f} G {G[i]:.3f}  B0 {B0[i]:.2f} B6 {B6[i]:.2f}")
