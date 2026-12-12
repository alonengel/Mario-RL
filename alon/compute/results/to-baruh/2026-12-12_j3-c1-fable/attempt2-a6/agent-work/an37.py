import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); valid = np.load(f"work/feats_{call}.npz")["valid"]
H = t["hidden"].astype(np.float32); ep = t["episode"]; x = t["x_before"]; h = np.load(f"work/h_{call}.npy")
n = len(h)
prev_ok = np.zeros(n, bool); prev_ok[1:] = (ep[1:] == ep[:-1]) & (h[1:] >= 0) & (h[:-1] >= 0) & (h[1:] <= 30) & (h[:-1] <= 30)
dh = np.zeros(n); dh[1:] = h[1:] - h[:-1]
stall = np.zeros(n, bool); stall[1:] = (ep[1:] == ep[:-1]) & (np.abs(x[1:] - x[:-1]) <= 1)
base = valid & prev_ok & (x > 150)
S = {"rise": base & (dh >= 3), "apex": base & (np.abs(dh) <= 2) & (h >= 6) & ~stall, "fall": base & (dh <= -3), "ground": base & (h <= 1) & (np.abs(dh) <= 1) & ~stall, "stall": valid & stall}
print({k: int(v.sum()) for k, v in S.items()})
units = [15, 158, 56, 428, 486, 422, 119, 473]
for u in units:
    print(f"unit {u}:")
    for T in (1.0, 2.0, 3.0, 4.0):
        print(f"   act>{T}: " + "  ".join(f"{k} {np.mean(H[m, u] > T):.2f}" for k, m in S.items()))
fam = H[:, [15, 158, 56, 428, 486, 422, 119]].sum(1)
print("family sum of 7:")
for T in (6, 9, 12, 15, 18, 21):
    print(f"   sum>{T}: " + "  ".join(f"{k} {np.mean(fam[m] > T):.2f}" for k, m in S.items()))
print("   means: " + "  ".join(f"{k} {fam[m].mean():.1f}" for k, m in S.items()))
