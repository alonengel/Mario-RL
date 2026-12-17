"""Handle scan for a Koopa-zone release (thresholded copy / capped ramp of one trained unit).
For every live unit u: per death game, the best (max) pre_u over its TK rows (A-held ground rows in front of the Koopa,
try4 greedy holds A); against the max of pre_u over the protected rows:
  TOFF: every try4 take-off (can_jump, try4 greedy holds A), all calls 0-5
  K13 : every k1-k3 hold after a recorded jump start (rising/apex, try4 greedy holds A), all calls 0-5
  KZ  : the same two sets restricted to the Koopa zone (x 1540-1700)
margin_g = max_TK(g) pre_u - max_P pre_u (> 0: a threshold exists that fires in game g and at no protected row).
Also: the number of protected rows above the game's best target value.
Usage: python work/analysis/koopa/ko06_scan.py > work/analysis/koopa/out_ko06_scan.txt
"""
import numpy as np
from kolib import HERE

S = dict(np.load(HERE / "sets.npz"))
pre = S["pre"].astype(np.float64)
live = np.flatnonzero((pre > 0).mean(0) > 0.001)
live = np.array([u for u in live if u not in (0, 1, 2, 4, 5, 6, 7, 10, 12, 11, 13)])
print(f"live units: {len(live)}")
TK, TOFF, K13 = S["TK"].astype(bool), S["TOFF"].astype(bool), S["K13"].astype(bool)
kz = (S["x"] >= 1540) & (S["x"] < 1700)
games = sorted(set(zip(S["call"][TK], S["ep"][TK])))
print("death games:", games)
P_all = TOFF | K13
P_kz = P_all & kz
rows = []
for u in live:
    v = pre[:, u]
    mp, mpk = v[P_all].max(), v[P_kz].max() if P_kz.any() else -np.inf
    mo = v[TOFF].max()
    best = []
    for (c, e) in games:
        m = TK & (S["call"] == c) & (S["ep"] == e)
        best.append(v[m].max())
    best = np.array(best)
    rows.append((u, best, mp, mpk, mo, (best - mp), (best - mpk)))
# rank by the number of games with a positive margin against all protected rows, then by the min margin
rows.sort(key=lambda r: (-(r[5] > 0).sum(), -np.sort(r[5])[-1]))
print("\nTop units by margin against ALL protected rows (TOFF + K13, calls 0-5):")
print("unit | best TK pre per game " + " ".join(f"c{c}e{e}" for c, e in games) + " | max P_all | max TOFF | max P_KZ")
for u, best, mp, mpk, mo, m1, m2 in rows[:25]:
    print(f"{u:4d} | " + " ".join(f"{b:7.1f}" for b in best) + f" | {mp:7.1f} | {mo:7.1f} | {mpk:7.1f} | "
          f"margins {' '.join(f'{x:+.1f}' for x in m1)}")
rows.sort(key=lambda r: (-(r[6] > 0).sum(), -np.sort(r[6])[-1]))
print("\nTop units by margin against the KOOPA-ZONE protected rows only (x 1540-1700):")
for u, best, mp, mpk, mo, m1, m2 in rows[:25]:
    print(f"{u:4d} | " + " ".join(f"{b:7.1f}" for b in best) + f" | {mp:7.1f} | {mo:7.1f} | {mpk:7.1f} | "
          f"margins(KZ) {' '.join(f'{x:+.1f}' for x in m2)}")
for u in (122, 129, 93, 26):
    r = [x for x in rows if x[0] == u]
    if r:
        u, best, mp, mpk, mo, m1, m2 = r[0]
        nab = [int((pre[P_all, u] > b).sum()) for b in best]
        print(f"\nunit {u}: best TK per game {np.round(best, 1)}; max P_all {mp:.1f} (TOFF {mo:.1f}); max P_KZ {mpk:.1f}; "
              f"protected rows above each game's best: {nab}")
