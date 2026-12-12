"""Offline check: apply a candidate network to the frames of an earlier call (same conv features) and show
where the decision (sign of Q1-Q0) would differ, and the new units' activations. No game is played."""
import sys, json
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1]); cand = sys.argv[2]; units = [int(u) for u in sys.argv[3].split(",")]
t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz"); p = np.load(f"work/pit_{call:03d}.npz")
X = f["feats"].astype(np.float32); valid = f["valid"]
w = dict(np.load(cand))
H = np.maximum(X @ w["7.weight"].T + w["7.bias"], 0)
Q = H @ w["9.weight"].T + w["9.bias"]
d_new = Q[:, 1] - Q[:, 0]; d_old = t["q"][:, 1] - t["q"][:, 0]
ep, xb = t["episode"], t["x_before"]; pl = p["pl"]
chg = valid & ((d_new > 0) != (d_old > 0))
print("frames", valid.sum(), "decision changed", chg.sum())
nop = valid & (pl < 0)
for u in units:
    print(f"unit {u}: active on {np.mean(H[valid, u] > 0):.3f} of frames; on no-pit frames {np.mean(H[nop, u] > 0):.4f} (max {H[nop, u].max():.2f}); x of no-pit activations:",
          np.unique((xb[nop & (H[:, u] > 0)] // 20) * 20))
print("changed decisions outside pit frames:", (chg & (pl < 0)).sum(), np.unique((xb[chg & (pl < 0)] // 20) * 20))
np.save("work/offline_dnew.npy", d_new); np.save("work/offline_H.npy", H[:, units])
if len(sys.argv) > 4:
    x0, x1 = int(sys.argv[4]), int(sys.argv[5]); eps = [int(a) for a in sys.argv[6:]]
    for e in (eps or range(30)):
        m = np.where((ep == e) & (xb >= x0) & (xb <= x1))[0]
        if len(m) == 0: continue
        print(f"--- ep {e}")
        line = [f"{xb[i]}:pl{pl[i]}:old{d_old[i]:+.1f}:new{d_new[i]:+.1f}:" + "/".join(f"{H[i,u]:.1f}" for u in units) for i in m]
        for k in range(0, len(line), 6): print("   " + "  ".join(line[k:k+6]))
