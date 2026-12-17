"""Handle scan at the x-1800 pair (delay / veto form): can a thresholded copy of one trained unit fire at the fatal
ground take-offs into the left face of the ? block at 1792 (c5 e26 s260 x 1750 dG1 64; c5 e28 s227 x 1740 dG1 73) and at
no other try4 take-off (TOFF, all calls 0-5) and no k1-k3 hold (K13)? Reports, per unit, min pre over the 2 targets minus
max over the protected rows, and the protected rows above the target minimum. Also the release form: the A-held ground
rows in front of the pair (x 1690-1800, dG1 30-110, try4 greedy holds A: 'TPAIR') against the same protected rows.
Usage: python work/analysis/koopa/ko10_pair_scan.py > work/analysis/koopa/out_ko10_pair_scan.txt
"""
import numpy as np
from kolib import HERE, short, HA

S = dict(np.load(HERE / "sets.npz"))
pre = S["pre"].astype(np.float64)
live = np.flatnonzero((pre > 0).mean(0) > 0.001)
live = np.array([u for u in live if u not in (0, 1, 2, 4, 5, 6, 7, 10, 11, 12, 13)])
TOFF, K13 = S["TOFF"].astype(bool), S["K13"].astype(bool)


def rowsel(c, e, s):
    return np.flatnonzero((S["call"] == c) & (S["ep"] == e) & (S["step"] == s))[0]


targets = [rowsel(5, 26, 260), rowsel(5, 28, 227)]
keep_ok = [rowsel(2, 24, 352), rowsel(5, 3, 220), rowsel(5, 6, 231)]
P = TOFF | K13
P[targets] = False
res = []
for u in live:
    v = pre[:, u]
    tmin = v[targets].min()
    mp = v[P].max()
    res.append((tmin - mp, u, tmin, mp, int((v[P] >= tmin).sum()), v[keep_ok]))
res.sort(reverse=True)
print("DELAY form: targets c5e26 s260, c5e28 s227 (try4 take-offs into the ? block 1792 face)")
print("unit  margin  target-min  protected-max  #protected>=target-min  [c2e24 s352, c5e3 s220, c5e6 s231]")
for m, u, tmin, mp, n, ko in res[:15]:
    print(f"{u:4d} {m:+7.2f} {tmin:+9.2f} {mp:+9.2f} {n:6d}   " + " ".join(f"{k:+6.1f}" for k in ko))
# release form
x, g = S["x"], S["dG1"]
TP = S["ground"].astype(bool) & (S["ah"] == 1) & HA[S["g4"]] & (x >= 1690) & (x < 1800) & (g >= 30) & (g <= 110)
print(f"\nRELEASE form: TPAIR = A-held ground rows at x 1690-1800, dG1 30-110, try4 greedy holds A: {TP.sum()} rows")
for p in np.flatnonzero(TP):
    print(f"   c{S['call'][p]} e{S['ep'][p]} s{S['step'][p]} x{x[p]} dG1 {g[p]:+.0f} g4 {short(S['g4'][p])} ap {S['ap4'][p]:+.2f}")
res = []
P2 = (TOFF | K13) & ~TP
for u in live:
    v = pre[:, u]
    res.append((v[TP].max() - v[P2].max(), u, v[TP].max(), v[P2].max()))
res.sort(reverse=True)
print("unit  margin(best target - protected max)  best target  protected max")
for m, u, a, b in res[:10]:
    print(f"{u:4d} {m:+7.2f} {a:+8.2f} {b:+8.2f}")
