"""Natural experiment: states sharing the same camera position (background identical).
Residual features (minus per-camera median) reveal Mario's (and enemies') contribution vs Mario's screen x."""
import numpy as np
from common import load, ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load()
x, ep, cam, sx = d["x_before"], d["episode"], d["cam"], d["sx"]
idx = d["idx"]
F = d["feat"].astype(np.float32)
L = np.load(ME / "labels.npz")
camv, ndiff = L["camv"], L["ndiff"]
live = np.load(ME / "live_features.npy")
ok = d["exact"] & (camv == 0)
keys, counts = np.unique(cam[ok], return_counts=True)
big = keys[counts >= 100]
print("camera positions with >=100 fixed-camera states:", [(int(k), int(c)) for k, c in zip(keys, counts) if c >= 100])
R = np.zeros_like(F)
use = np.zeros(len(x), bool)
for k in big:
    m = ok & (cam == k)
    med = np.median(F[m], 0)
    R[m] = F[m] - med
    use |= m
print("states used:", use.sum())
sxu = sx[use]
print("Mario screen-x distribution among used:", np.histogram(sxu, [-10, 7, 20, 40, 60, 80, 100, 130])[0])
# Mario at left edge (sx<=6) vs Mario elsewhere (sx>=20) - residual difference
left = use & (sx <= 6)
away = use & (sx >= 20)
# exclude states where Mario is at left edge for the median computation? (most of the stuck states ARE left edge,
# so the median is the left-edge appearance) -> compare left vs away residuals directly
Ra, Rb = R[left][:, live], R[away][:, live]
ma, mb = Ra.mean(0), Rb.mean(0)
sa, sb = Ra.std(0), Rb.std(0)
score = (ma - mb) / np.sqrt(0.5 * (sa ** 2 + sb ** 2) + 1e-3)
o = np.argsort(-np.abs(score))[:25]
print(f"\nleft-edge Mario (n={left.sum()}) vs Mario away (n={away.sum()}) in fixed-camera scenes; residual features")
for k in o:
    f = live[k]
    c, r, col = f // 49, (f % 49) // 7, f % 7
    print(f"   f{f:4d} ch{c:2d} r{r} c{col}: left {ma[k]:+5.2f}±{sa[k]:4.2f} away {mb[k]:+5.2f}±{sb[k]:4.2f} d'={score[k]:+5.2f}  raw left {F[left, f].mean():5.2f} raw away {F[away, f].mean():5.2f}")
# per-camera breakdown of the counts
for k in big:
    m = use & (cam == k)
    print(f" cam {k}: n={m.sum()} left={int((m & left).sum())} away={int((m & away).sum())} eps={np.unique(ep[m]).tolist()}")
