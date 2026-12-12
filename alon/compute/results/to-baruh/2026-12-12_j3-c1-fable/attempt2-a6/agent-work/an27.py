import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); valid = np.load(f"work/feats_{call}.npz")["valid"]
H = t["hidden"].astype(np.float32); ep = t["episode"]; x = t["x_before"]; h = np.load(f"work/h_{call}.npy")
w = dict(np.load("log/steps/02/network.npz")); d = w["9.weight"][1] - w["9.weight"][0]
n = len(h)
prev_ok = np.zeros(n, bool); prev_ok[1:] = (ep[1:] == ep[:-1]) & (h[1:] >= 0) & (h[:-1] >= 0) & (h[1:] <= 30) & (h[:-1] <= 30)
dh = np.zeros(n); dh[1:] = h[1:] - h[:-1]
rising = valid & prev_ok & (dh >= 3) & (x > 150)
ground = valid & prev_ok & (h <= 1) & (np.abs(dh) <= 1) & (x > 150)
falling = valid & prev_ok & (dh <= -3) & (x > 150)
print("rising", rising.sum(), "ground", ground.sum(), "falling", falling.sum())
def stats(m): return H[m].mean(0), (H[m] > 0.05).mean(0)
mr, fr = stats(rising); mg, fg = stats(ground); mf, ff = stats(falling)
sd = H[valid].std(0) + 1e-6
for name, s in (("RISING vs rest", (mr - np.maximum(mg, mf)) / sd), ("GROUND vs rest", (mg - np.maximum(mr, mf)) / sd), ("FALLING vs rest", (mf - np.maximum(mr, mg)) / sd)):
    print(name)
    for u in np.argsort(-s)[:8]:
        print(f"  unit {u:3d} W9diff {d[u]:+.2f}: rising {mr[u]:.2f}/{fr[u]:.2f}  ground {mg[u]:.2f}/{fg[u]:.2f}  falling {mf[u]:.2f}/{ff[u]:.2f}")
