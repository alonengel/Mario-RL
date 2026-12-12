import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); valid = np.load(f"work/feats_{call}.npz")["valid"]
H = t["hidden"].astype(np.float32); ep = t["episode"]; x = t["x_before"]; h = np.load(f"work/h_{call}.npy"); q = t["q"]; dq = q[:, 1] - q[:, 0]
w = dict(np.load("log/steps/02/network.npz")); d = w["9.weight"][1] - w["9.weight"][0]; b = w["9.bias"][1] - w["9.bias"][0]
C = H * d
n = len(h)
prev_ok = np.zeros(n, bool); prev_ok[1:] = (ep[1:] == ep[:-1]) & (h[1:] >= 0) & (h[:-1] >= 0) & (h[1:] <= 30) & (h[:-1] <= 30)
dh = np.zeros(n); dh[1:] = h[1:] - h[:-1]
stall = np.zeros(n, bool); stall[1:] = (ep[1:] == ep[:-1]) & (np.abs(x[1:] - x[:-1]) <= 1)
base = valid & prev_ok & (x > 150)
S = {"rise": base & (dh >= 3), "apex": base & (np.abs(dh) <= 2) & (h >= 6) & ~stall, "fall": base & (dh <= -3), "ground": base & (h <= 1) & (np.abs(dh) <= 1) & ~stall, "stall": valid & stall}
for thr in (0.3, 0.5):
    big = (np.abs(d) >= thr); big[[0, 1]] = False        # my own two units kept separate
    mine = np.zeros(512, bool); mine[[0, 1]] = True
    small = ~big & ~mine
    print(f"threshold |diff|>={thr}: {big.sum()} big units; bias diff {b:+.3f}")
    for k, m in S.items():
        A = C[m][:, big].sum(1); V = C[m][:, small].sum(1) + b; M = C[m][:, mine].sum(1)
        tot = dq[m]
        # sign agreement and what doubling A would do
        new = 2 * A + V + M
        print(f"   {k:6s} n {m.sum():4d}: adv mean {A.mean():+.2f} (frac>0 {np.mean(A > 0.05):.2f}, frac<0 {np.mean(A < -0.05):.2f}, |A|<0.05 {np.mean(np.abs(A) <= 0.05):.2f}) | value+bias mean {V.mean():+.2f} std {V.std():.2f} | press now {np.mean(tot > 0):.2f} -> with adv x2 {np.mean(new > 0):.2f}")
