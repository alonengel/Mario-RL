"""Mario-relative test. For near-scroll rows (m 100..125), Mario's cell row rM = the 7x7 cell row whose centre
(8r+17.5) is closest to Mario's body centre (feet y - 2.5). For every active channel, relative cell-row offset
dr = r - rM in -3..+3 and grid col k in 1..4, take the feature F[c, rM+dr, k] (NaN if off-grid) and compute AUC(D>U),
AUC(D>G) pooled over heights, plus per-band AUC(D>U) for the best (c, dr, k). Also column sums over all rows r at
k = 2, 3. Statistics only. -> s4_mario_rel.txt"""
import numpy as np

from auclib import OUT, auc, load0

d, t = load0()
F = d["feat"].reshape(-1, 64, 7, 7)
ph, y, m = d["phase"], d["y"], d["m"]
ALIVE = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
near = (m >= 100) & (m <= 125) & (ph <= 2)
yc = y - 2.5
rM = np.clip(np.rint((yc - 17.5) / 8).astype(int), 0, 6)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


P(f"near-scroll rows with phase G/U/D: {near.sum()}; Mario cell row rM histogram: "
  + str({int(k): int(v) for k, v in zip(*np.unique(rM[near], return_counts=True))}))
idx = np.flatnonzero(near)
res = []
for c in ALIVE:
    for dr in range(-3, 4):
        for k in range(1, 5):
            r = rM[idx] + dr
            ok = (r >= 0) & (r <= 6)
            ii = idx[ok]
            v = F[ii, c, r[ok], k][:, None]
            p = ph[ii]
            aDU = auc(v[p == 2], v[p == 1])[0]
            aDG = auc(v[p == 2], v[p == 0])[0]
            res.append((c, dr, k, aDU, aDG, ok.sum(), v[p == 2].mean(), v[p == 1].mean(), v[p == 0].mean()))
res.sort(key=lambda z: -abs(z[3] - 0.5))
P("\nMario-relative features, pooled over heights, top 30 by |AUC(D>U) - 0.5|:")
P(" ch  dr  k   AUC(D>U) AUC(D>G)   n   mean D / U / G")
for c, dr, k, a, g, n, mD, mU, mG in res[:30]:
    P(f" {c:2d} {dr:+d}  {k}    {a:.3f}    {g:.3f}  {n:5d}  {mD:.2f} / {mU:.2f} / {mG:.2f}")

# column sums: S_c = sum over rows r of F[c, r, k] for k in (2, 3) -- position-invariant along the vertical
P("\ncolumn sums over all 7 rows at grid cols 2+3 (vertical-position invariant), AUC(D>U) per band and pooled:")
BANDS = [(16, 32), (32, 40), (40, 48), (48, 56), (56, 64), (64, 72)]
P(" ch  pooled DU  DG  | " + " ".join(f"[{lo},{hi})" for lo, hi in BANDS))
for c in ALIVE:
    S = F[:, c, :, 2:4].sum((1, 2))[:, None]
    a = auc(S[near & (ph == 2)], S[near & (ph == 1)])[0]
    g = auc(S[near & (ph == 2)], S[near & (ph == 0)])[0]
    per = []
    for lo, hi in BANDS:
        b = near & (y >= lo) & (y < hi)
        per.append(auc(S[b & (ph == 2)], S[b & (ph == 1)])[0])
    P(f" {c:2d}    {a:.3f}  {g:.3f} | " + "  ".join(f"{v:.3f}  " for v in per))
(OUT / "s4_mario_rel.txt").write_text("\n".join(lines), encoding="utf-8")
