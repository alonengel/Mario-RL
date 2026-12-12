import numpy as np, sys
sys.path.insert(0, "work")
from mario_det import mario_bottom
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = "002"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
F = zf["f"]; valid = zf["valid"]; P = t["picture"]; ep = t["episode"]; x = t["x_before"]
hb = np.array([mario_bottom(p) for p in P]); h = np.where(hb >= 0, 71 - hb, -1)
np.save(f"work/h_{call}.npy", h)
n = len(h)
prev_ok = np.zeros(n, bool); prev_ok[1:] = (ep[1:] == ep[:-1]) & (h[1:] >= 0) & (h[:-1] >= 0) & (h[1:] <= 30) & (h[:-1] <= 30)
dh = np.zeros(n); dh[1:] = h[1:] - h[:-1]
rising = valid & prev_ok & (dh >= 3) & (x > 150)
other = valid & prev_ok & (dh <= 1) & (x > 150)          # falling, level, or on the ground
ground = valid & prev_ok & (h <= 1) & (np.abs(dh) <= 1) & (x > 150)
falling = valid & prev_ok & (dh <= -3) & (x > 150)
print("rising", rising.sum(), "other", other.sum(), "ground", ground.sum(), "falling", falling.sum())
fr = (F[rising] > 0.1).mean(0); fo = (F[other] > 0.1).mean(0); fg = (F[ground] > 0.1).mean(0); ff = (F[falling] > 0.1).mean(0)
mr = F[rising].mean(0); mo = F[other].mean(0)
score = fr - fo
for i in np.argsort(-score)[:15]:
    ch, r, c = i // 49, (i % 49) // 7, i % 7
    print(f"  ch{ch:2d} r{r} c{c}: rising frac {fr[i]:.2f} mean {mr[i]:.2f} | other frac {fo[i]:.2f} mean {mo[i]:.2f} | ground {fg[i]:.2f} falling {ff[i]:.2f}")
# combined channel sums over positions around mario (rows 2..6, cols 3..5)
Fr = F.reshape(-1, 64, 7, 7)[:, :, 2:7, 3:6].sum((2, 3))
sr = (Fr[rising] > 0.2).mean(0); so = (Fr[other] > 0.2).mean(0); sg = (Fr[ground] > 0.2).mean(0); sf = (Fr[falling] > 0.2).mean(0)
print("channel sums over rows 2-6, cols 3-5:")
for ch in np.argsort(-(sr - so))[:8]:
    print(f"  ch{ch:2d}: rising {sr[ch]:.2f} mean {Fr[rising][:, ch].mean():.2f} | other {so[ch]:.2f} mean {Fr[other][:, ch].mean():.2f} | ground {sg[ch]:.2f} falling {sf[ch]:.2f}")
