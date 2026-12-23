import sys, numpy as np
sys.path.insert(0, "work")
from util import *
call = 0
t = load(call); S = np.load(f"work/S{call}.npy"); M = np.load(f"work/M{call}.npy")
code = t["hidden"][:, :32]
x = t["x_before"]; ep = t["episode"]
same = np.r_[False, ep[1:] == ep[:-1]]
dx = np.r_[0, x[1:] - x[:-1]]; dx[~same] = 0
np.set_printoptions(linewidth=250, precision=2, suppress=True)
print("x - S when running (dx >= 10):", np.percentile((x - S)[dx >= 10], [5, 25, 50, 75, 95]))
bw = 4
b = np.floor(S / bw).astype(int)
bins = np.arange(b.max() + 1)
mean = np.full((len(bins), 32), np.nan); cnt = np.zeros(len(bins), int); resid = np.zeros(len(bins))
for k in bins:
    m = b == k
    cnt[k] = m.sum()
    if m.sum() >= 1:
        mean[k] = code[m].mean(0)
        resid[k] = np.sqrt(((code[m] - mean[k]) ** 2).sum(1).mean())
print("bins", len(bins), "with data", (cnt > 0).sum())
print("S     n   |mean|  resid_rms  d(+4px) d(+12px) d(+24px)  nearest_alias_dist(>48px away)")
for k in bins[::3]:
    if cnt[k] == 0: continue
    d = lambda j: np.linalg.norm(mean[k + j] - mean[k]) if k + j < len(bins) and cnt[k + j] > 0 else np.nan
    far = [np.linalg.norm(mean[j] - mean[k]) for j in bins if abs(j - k) * bw > 48 and cnt[j] > 0]
    print(f"{k*bw:4d} {cnt[k]:4d}  {np.linalg.norm(mean[k]):5.2f}   {resid[k]:5.2f}     {d(1):5.2f}  {d(3):5.2f}   {d(6):5.2f}     {min(far) if far else np.nan:5.2f}")
np.save("work/gamma0.npy", mean)
