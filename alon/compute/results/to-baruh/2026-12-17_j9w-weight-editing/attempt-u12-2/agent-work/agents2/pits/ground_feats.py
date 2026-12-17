"""Can conv features tell 'Mario on the ground' from 'Mario in the air' near the pits?
States: x 960-1440 with the tracker's feet row known. G = feet 71..73, AIR = feet <= 67. AUC per feature.
Also the same for hidden units of the current network (pre-activations)."""
from pathlib import Path

import numpy as np

from common import feats, net, pre

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data.npz")
Fs = {c: feats(c)[0] for c in (0, 1, 2)}
F = np.stack([Fs[c][i] for c, i in zip(D["call"], D["tidx"])])
x, feet = D["x"], D["feet"]
ahead = np.where(x < 1140, 1104 - x, 1376 - x)
reg = (x >= 960) & (x <= 1440) & np.isfinite(feet) & (ahead > -12) & (ahead < 130)
G = reg & (feet >= 71) & (feet <= 73)
A = reg & (feet <= 67)
print("ground", G.sum(), "air", A.sum())


def auc(v, pos, neg):
    a, b = v[pos], v[neg]
    allv = np.concatenate([a, b])
    r = allv.argsort().argsort() + 1.0
    ra = r[: len(a)].sum()
    return (ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


res = []
for f in range(3136):
    v = F[:, f]
    if v[reg].max() <= 0:
        continue
    res.append((auc(v, G, A), f))
res.sort()
print("features most higher in AIR (AUC ground>air smallest):")
for a_, f in res[:10]:
    print(f"  f{f:4d}(c{f // 49:2d} r{(f % 49) // 7} c{f % 7}) AUC {a_:.3f}  G mean {F[G, f].mean():.2f} AIR mean {F[A, f].mean():.2f}")
print("features most higher on GROUND:")
for a_, f in res[::-1][:10]:
    print(f"  f{f:4d}(c{f // 49:2d} r{(f % 49) // 7} c{f % 7}) AUC {a_:.3f}  G mean {F[G, f].mean():.2f} AIR mean {F[A, f].mean():.2f}")
w = net("s2")
Z = pre(w, F)
ru = sorted(((auc(Z[:, u], G, A), u) for u in range(512)))
print("hidden units (s2 pre-activation), lowest/highest AUC ground>air:")
print("  ", [(u, round(a_, 3)) for a_, u in ru[:6]], [(u, round(a_, 3)) for a_, u in ru[-6:]])
