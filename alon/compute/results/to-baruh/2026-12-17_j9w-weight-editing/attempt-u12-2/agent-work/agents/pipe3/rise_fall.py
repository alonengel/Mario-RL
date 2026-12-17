"""Within 'Mario in the air, low-mid height, approaching pipe 3' states (x 655..718, 4<=h<=55, all games, all times),
compare rising vs falling: hidden units and conv features with the largest standardized separation."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
x = t["x_before"]
H = t["hidden"].astype(np.float32)
h, hprev, phase = ph["h"], ph["hprev"], ph["phase"]
dh = h - hprev
base = exact & (x >= 655) & (x <= 718) & (h >= 4) & (h <= 55) & np.isfinite(dh)
RI = base & (dh > 5)
FA = base & (dh < -5)
print("rising", RI.sum(), "falling", FA.sum())


def sep(A, B, M):
    ma, mb = M[A].mean(0), M[B].mean(0)
    sa, sb = M[A].std(0), M[B].std(0)
    d = (ma - mb) / (np.sqrt(0.5 * (sa ** 2 + sb ** 2)) + 1e-3)
    return ma, mb, d


ma, mb, d = sep(RI, FA, H)
print("hidden units, rising vs falling (d = standardized mean difference)")
for u in np.argsort(-np.abs(d))[:15]:
    print(f"  unit {u:3d}: rise {ma[u]:6.2f}  fall {mb[u]:6.2f}  d {d[u]:5.2f}  frac active overall {(H[:, u] > 0).mean():.2f}")
ma, mb, d = sep(RI, FA, F)
print("conv features, rising vs falling")
for f in np.argsort(-np.abs(d))[:25]:
    c, r, cc = f // 49, (f % 49) // 7, f % 7
    print(f"  feat {f:4d} (ch {c:2d}, r {r}, c {cc}): rise {ma[f]:6.2f} fall {mb[f]:6.2f} d {d[f]:5.2f}  frac>0 rise {(F[RI, f] > 0).mean():.2f} fall {(F[FA, f] > 0).mean():.2f}")
