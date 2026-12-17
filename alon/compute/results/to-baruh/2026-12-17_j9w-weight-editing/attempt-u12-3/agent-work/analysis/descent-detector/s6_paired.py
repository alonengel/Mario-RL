"""Paired within-jump test (controls for scene and height). For every jump (an UP run followed, possibly after APEX
rows, by a DOWN run, same episode, consecutive rows), pair each DOWN row with the UP row of the same jump whose feet
row is closest (|dy| <= 3). Rows must be near the scroll column (m 100..125). For each conv feature: sign consistency
P(F_down > F_up) (ties half) over pairs, and the mean difference. Also the same for DOWN vs the first GROUND row
after the landing (same jump), and for hidden-free summaries per channel at the Mario-relative cell. Statistics only.
-> s6_paired.txt, paired.npz"""
import numpy as np

from auclib import OUT, load0

d, t = load0()
F, ph, y, m, ep = d["feat"], d["phase"], d["y"], d["m"], d["ep"]
n = len(ph)
near = (m >= 100) & (m <= 125)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


# consecutive rows of the same episode in the rebuilt set: rows are sorted by trace index
same_next = np.r_[ep[1:] == ep[:-1], False] & np.r_[np.diff(d["rows"]) == 1, False]
pairs_du, pairs_dg = [], []
k = 0
jumps = 0
while k < n:
    if ph[k] == 1:
        u0 = k
        while k + 1 < n and same_next[k] and ph[k + 1] == 1:
            k += 1
        u1 = k
        j = k
        while j + 1 < n and same_next[j] and ph[j + 1] == 3:
            j += 1
        if j + 1 < n and same_next[j] and ph[j + 1] == 2:
            d0 = j + 1
            d1 = d0
            while d1 + 1 < n and same_next[d1] and ph[d1 + 1] == 2:
                d1 += 1
            jumps += 1
            ups = np.arange(u0, u1 + 1)
            g = d1 + 1 if (d1 + 1 < n and same_next[d1] and ph[d1 + 1] == 0) else -1
            for dr in range(d0, d1 + 1):
                if not near[dr]:
                    continue
                cand = ups[near[ups]]
                if len(cand):
                    jj = cand[np.argmin(np.abs(y[cand] - y[dr]))]
                    if abs(y[jj] - y[dr]) <= 3:
                        pairs_du.append((dr, jj))
                if g >= 0 and near[g] and dr == d1:
                    pairs_dg.append((dr, g))
            k = d1 + 1
            continue
    k += 1
pairs_du = np.array(pairs_du)
pairs_dg = np.array(pairs_dg)
P(f"jumps found {jumps}; DOWN-UP pairs (near scroll, |dy|<=3): {len(pairs_du)} from "
  f"{len(np.unique(ep[pairs_du[:, 0]]))} episodes; LAND-row vs next GROUND pairs: {len(pairs_dg)}")
P("pair feet-row histogram (DOWN row): " + str(np.histogram(y[pairs_du[:, 0]], bins=[16, 32, 40, 48, 56, 64, 72, 90])[0].tolist())
  + " for bands [16,32,40,48,56,64,72,90)")
diff = F[pairs_du[:, 0]] - F[pairs_du[:, 1]]
cons = (diff > 0).mean(0) + 0.5 * (diff == 0).mean(0)
scale = np.percentile(F[near], 95, axis=0) + 1e-6
md = diff.mean(0) / scale
np.savez(OUT / "paired.npz", pairs_du=pairs_du, pairs_dg=pairs_dg, cons=cons, md=md)


def name(j):
    return f"{j:4d}(c{j // 49:2d},r{(j % 49) // 7},k{j % 7})"


o = np.argsort(-np.abs(cons - 0.5))
P("\nDOWN vs UP same jump, same height: top 25 features by sign consistency P(D > U)")
P(" feature          P(D>U)  mean diff / p95   frac pairs nonzero")
for j in o[:25]:
    nz = ((F[pairs_du[:, 0], j] > 0) | (F[pairs_du[:, 1], j] > 0)).mean()
    P(f" {name(j)}   {cons[j]:.3f}    {md[j]:+.3f}           {nz:.2f}")
# Per channel: best feature consistency
P("\nper active channel: max and min sign consistency over its 49 cells (and cell)")
ALIVE = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
for c in ALIVE:
    cc = cons[c * 49:(c + 1) * 49]
    P(f"  ch {c:2d}: max {cc.max():.3f} at (r{cc.argmax() // 7},k{cc.argmax() % 7})   min {cc.min():.3f} at "
      f"(r{cc.argmin() // 7},k{cc.argmin() % 7})")
# By height band: consistency for the top features
P("\nconsistency of the top 8 features within height bands of the DOWN row:")
bands = [(16, 40), (40, 48), (48, 56), (56, 64), (64, 72)]
P(" feature           " + " ".join(f"[{lo},{hi})" for lo, hi in bands))
for j in o[:8]:
    s = []
    for lo, hi in bands:
        b = (y[pairs_du[:, 0]] >= lo) & (y[pairs_du[:, 0]] < hi)
        s.append(f"{cons[j] if False else ((diff[b, j] > 0).mean() + 0.5 * (diff[b, j] == 0).mean()):.2f}(n{b.sum()})")
    P(f" {name(j)}  " + "  ".join(s))
if len(pairs_dg):
    dg = F[pairs_dg[:, 0]] - F[pairs_dg[:, 1]]
    cg = (dg > 0).mean(0) + 0.5 * (dg == 0).mean(0)
    og = np.argsort(-np.abs(cg - 0.5))
    P(f"\nLAST DOWN row of a jump vs the GROUND row right after it (n={len(pairs_dg)}): top 12 features")
    for j in og[:12]:
        P(f" {name(j)}   P(D>G) {cg[j]:.3f}")
(OUT / "s6_paired.txt").write_text("\n".join(lines), encoding="utf-8")
