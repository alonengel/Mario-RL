"""What would change if the output difference of some existing units were scaled? (offline, on stored frames)"""
import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1]); units = [int(u) for u in sys.argv[2].split(",")]; scale = float(sys.argv[3])
t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz")
w = dict(np.load(f"log/calls/{call:03d}/weights.npz")); dW = w["9.weight"][1] - w["9.weight"][0]
H = t["hidden"].astype(np.float32); xb = t["x_before"]; ep = t["episode"]; act = t["action"]
d = t["q"][:, 1] - t["q"][:, 0]
state = np.load(f"work/state_{call:03d}.npy") if False else None
add = np.zeros(len(d))
for u in units:
    c = H[:, u] * dW[u]
    print(f"unit {u} diff {dW[u]:+.2f}: active {np.mean(H[:, u] > 0):.3f}, mean contribution when active {c[H[:, u] > 0].mean():+.2f}, active by x bin(200):",
          {int(k): int(n) for k, n in zip(*np.unique((xb[H[:, u] > 0] // 200) * 200, return_counts=True))})
    add += (scale - 1) * c
dn = d + add
flip_up = (d <= 0) & (dn > 0); flip_dn = (d > 0) & (dn <= 0)
print("flips 0->1:", flip_up.sum(), "by x bin(100):", {int(k): int(n) for k, n in zip(*np.unique((xb[flip_up] // 100) * 100, return_counts=True))})
print("flips 1->0:", flip_dn.sum(), "by x bin(100):", {int(k): int(n) for k, n in zip(*np.unique((xb[flip_dn] // 100) * 100, return_counts=True))})
mrow = f["mrow"]
print("flips 0->1 with Mario seen in the air:", int((flip_up & (mrow >= 0)).sum()), " at ground level/unknown:", int((flip_up & (mrow < 0)).sum()))
