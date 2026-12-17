"""Same scene (cam~614): Mario at left edge (on pipe 2) vs Mario at pipe 3 (sx>=95). Which features differ?"""
import numpy as np
from deteval import data

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = data()
F = d["feat"].astype(np.float32)
cam, sx, camv, ex = d["cam"], d["sx"], d["camv"], d["exact"]
live = np.load(__import__("common").ME / "live_features.npy")
scene = ex & (np.abs(cam - 614) < 3)
A = scene & (sx <= 6)
B = scene & (sx >= 95)
print("left edge n", A.sum(), " at pipe3 n", B.sum(), " camv==0 among B:", int((B & (camv == 0)).sum()))
a, b = F[A][:, live], F[B][:, live]
ma, mb, sa, sb = a.mean(0), b.mean(0), a.std(0), b.std(0)
score = (ma - mb) / np.sqrt(0.5 * (sa ** 2 + sb ** 2) + 1e-3)
o = np.argsort(-np.abs(score))[:20]
for k in o:
    f = live[k]
    c, r, col = f // 49, (f % 49) // 7, f % 7
    print(f"   f{f:4d} ch{c:2d} r{r} c{col}: left {ma[k]:5.2f}±{sa[k]:4.2f} at-pipe3 {mb[k]:5.2f}±{sb[k]:4.2f} d'={score[k]:+5.2f}")
