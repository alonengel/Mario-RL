"""Apply a candidate network to the frames of earlier calls; report unit activity and changed decisions."""
import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]; cand = sys.argv[2]; units = [int(u) for u in sys.argv[3].split(",")]
w = dict(np.load(cand))
for call in calls:
    t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz"); p = np.load(f"work/pit_{call:03d}.npz")
    X = f["feats"].astype(np.float32); valid = f["valid"]
    H = np.maximum(X @ w["7.weight"].T + w["7.bias"], 0)
    Q = H @ w["9.weight"].T + w["9.bias"]
    d_new = Q[:, 1] - Q[:, 0]; d_old = t["q"][:, 1] - t["q"][:, 0]
    xb = t["x_before"]; pl = p["pl"]
    chg = valid & ((d_new > 0) != (d_old > 0))
    print(f"call {call}: frames {valid.sum()} decision changed {chg.sum()}; by x bin(40): ", {int(b): int(n) for b, n in zip(*np.unique((xb[chg] // 40) * 40, return_counts=True))})
    nop = valid & (pl < 0)
    for u in units:
        a = H[:, u]
        print(f"   unit {u}: active {np.mean(a[valid] > 0):.3f}; no-pit frames active {np.mean(a[nop] > 0):.4f} max {a[nop].max():.2f} at x bins {np.unique((xb[nop & (a > 0)] // 40) * 40).tolist()}")
    np.save(f"work/off_d_{call}.npy", d_new); np.save(f"work/off_H_{call}.npy", H[:, units])
