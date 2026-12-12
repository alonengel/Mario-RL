import numpy as np, sys
sys.path.insert(0, "work")
from mario_det import mario_bottom
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/000/trace.npz"); z = np.load("work/feats_000.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
P = t["picture"]; x = t["x_before"]
hb = np.array([mario_bottom(p) for p in P]); h = np.where(hb >= 0, 71 - hb, -1)
np.save("work/h_000.npy", h)
ok = valid & (h >= 0) & (h <= 26) & (x > 150)
g = ok & (h <= 1); a = ok & (h >= 6)
print("ground frames", g.sum(), "air frames", a.sum())
res = []
for r in (4, 5, 6):
    for c in (3, 4, 5):
        mg = f[g][:, :, r, c].mean(0); ma = f[a][:, :, r, c].mean(0)
        fg = (f[g][:, :, r, c] > 0.1).mean(0); fa = (f[a][:, :, r, c] > 0.1).mean(0)
        for ch in range(64):
            res.append((fg[ch] - fa[ch], ch, r, c, mg[ch], ma[ch], fg[ch], fa[ch]))
res.sort()
print("most AIR-selective (frac>0.1 air - ground):")
for d, ch, r, c, mg, ma, fg, fa in res[:12]:
    print(f"  ch{ch:2d} r{r} c{c}: ground mean {mg:.2f} frac {fg:.2f} | air mean {ma:.2f} frac {fa:.2f}")
print("most GROUND-selective:")
for d, ch, r, c, mg, ma, fg, fa in res[::-1][:12]:
    print(f"  ch{ch:2d} r{r} c{c}: ground mean {mg:.2f} frac {fg:.2f} | air mean {ma:.2f} frac {fa:.2f}")
