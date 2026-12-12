import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
F = zf["f"]; valid = zf["valid"]; ep = t["episode"]; x = t["x_before"]; h = np.load(f"work/h_{call}.npy")
n = len(h)
prev_ok = np.zeros(n, bool); prev_ok[1:] = (ep[1:] == ep[:-1]) & (h[1:] >= 0) & (h[:-1] >= 0) & (h[1:] <= 30) & (h[:-1] <= 30)
dh = np.zeros(n); dh[1:] = h[1:] - h[:-1]
falling = valid & prev_ok & (dh <= -3) & (x > 150)
rising = valid & prev_ok & (dh >= 2) & (x > 150)
ground = valid & prev_ok & (np.abs(dh) <= 1) & (x > 150)
print("falling", falling.sum(), "rising", rising.sum(), "level/ground", ground.sum())
ff = (F[falling] > 0.1).mean(0); fr = (F[rising] > 0.1).mean(0); fg = (F[ground] > 0.1).mean(0)
mf = F[falling].mean(0)
score = ff - np.maximum(fr, fg) * 3
for i in np.argsort(-score)[:25]:
    ch, r, c = i // 49, (i % 49) // 7, i % 7
    print(f"  ch{ch:2d} r{r} c{c}: falling frac {ff[i]:.2f} mean {mf[i]:.2f} | rising {fr[i]:.2f} | level {fg[i]:.2f}")
# per-channel union over rows 1..6 and cols 3..5 (max)
Fm = F.reshape(-1, 64, 7, 7)[:, :, 1:7, 3:6].max((2, 3))
uf = (Fm[falling] > 0.15).mean(0); ur = (Fm[rising] > 0.15).mean(0); ug = (Fm[ground] > 0.15).mean(0)
print("channel max over rows 1-6, cols 3-5 (>0.15):")
for ch in np.argsort(-(uf - 2 * np.maximum(ur, ug)))[:8]:
    print(f"  ch{ch:2d}: falling {uf[ch]:.2f} rising {ur[ch]:.2f} level {ug[ch]:.2f}")
