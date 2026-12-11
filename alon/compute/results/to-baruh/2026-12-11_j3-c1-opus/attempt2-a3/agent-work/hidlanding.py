"""Hidden-unit selectivity for pre-landing (late descent) vs on-ground and early-ascent states."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz")); d = (w["9.weight"][1] - w["9.weight"][0]).astype(float)
Hs, L = [], []
for call in (0, 1, 2, 3):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    ep = t["episode"]; b = p["bottom"]; h = np.where(b >= 0, 72 - b, 99); N = len(ep)
    lab = np.zeros(N, int)
    for i in range(1, N - 1):
        if not (ep[i + 1] == ep[i] == ep[i - 1]) or 99 in (h[i - 1], h[i], h[i + 1]): continue
        if 3 < h[i] < 25 and h[i + 1] <= 2 and h[i - 1] > h[i]: lab[i] = 1          # pre-landing
        elif h[i] <= 1 and h[i - 1] <= 1: lab[i] = 2                               # on ground
        elif 3 < h[i] < 30 and h[i] - h[i - 1] >= 3: lab[i] = 3                    # rising
        elif 3 < h[i] < 30 and h[i] - h[i - 1] <= -3: lab[i] = 4                   # falling (not last)
    Hs.append(t["hidden"].astype(float)); L.append(lab)
H = np.concatenate(Hs); L = np.concatenate(L)
pre, gnd, ris, fal = L == 1, L == 2, L == 3, L == 4
print("pre-landing", pre.sum(), "ground", gnd.sum(), "rising", ris.sum(), "falling", fal.sum())
alive = H.max(0) > 0
for name, A in [("falling+pre-landing", pre | fal)]:
    B = gnd | ris
    sc = []
    for u in np.flatnonzero(alive):
        va, vb = H[A, u], H[B, u]
        thr = np.percentile(vb, 98)
        sc.append((np.mean(va > thr), u, thr, np.mean(vb > thr)))
    sc.sort(reverse=True)
    print(name, "vs ground+rising: units most often above the 98th pct of ground+rising")
    for fa, u, thr, fb in sc[:8]:
        print(f"  u{u:3d} d={d[u]:+.2f}: frac>thr({thr:.2f}) falling {fa:.2f} vs ground/rising {fb:.2f} | mean fall {H[A, u].mean():.2f} gnd {H[gnd, u].mean():.2f} rise {H[ris, u].mean():.2f}")
