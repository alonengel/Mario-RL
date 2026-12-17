"""Within tall-pipe scenes: camera static vs scrolling. Which features separate them in BOTH pipe-3 and pipe-4 scenes?"""
import numpy as np
from deteval import data
from common import ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = data()
F = d["feat"].astype(np.float32)
x, camv, ex, sx = d["x_before"], d["camv"], d["exact"], d["sx"]
live = np.load(ME / "live_features.npy")
f2391 = F[:, 2391]
scen = {
    "pipe2/3 area x560-730": (x >= 560) & (x <= 730),
    "pipe4 area x760-905": (x >= 760) & (x <= 905),
}
scores = []
for name, sc in scen.items():
    st = ex & sc & (camv == 0)
    mv = ex & sc & (camv >= 12)
    a, b = F[st][:, live], F[mv][:, live]
    ma, mb, sa, sb = a.mean(0), b.mean(0), a.std(0), b.std(0)
    s = (ma - mb) / np.sqrt(0.5 * (sa ** 2 + sb ** 2) + 1e-3)
    scores.append(s)
    print(f"{name}: static n={st.sum()} scrolling n={mv.sum()}")
s1, s2 = scores
both = np.where(np.sign(s1) == np.sign(s2), np.minimum(np.abs(s1), np.abs(s2)), 0)
o = np.argsort(-both)[:20]
sp = np.load(ME / "scroll_probe.npz")
probe_change = (sp["s3"] - sp["s0"]).mean(0)
print("features separating static vs scrolling in both scenes (min |d'|), with the synthetic scroll-probe change:")
for k in o:
    f = live[k]
    c, r, col = f // 49, (f % 49) // 7, f % 7
    print(f"   f{f:4d} ch{c:2d} r{r} c{col}: d' pipe3 {s1[k]:+5.2f} pipe4 {s2[k]:+5.2f}   probe(s=3) change {probe_change[f]:+5.2f}")
