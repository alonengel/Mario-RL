"""Units that are on while Mario rises through rows 5 and 6, and off when he is not rising (also high up).
Awake states of calls 0, 2, 3."""
import numpy as np

from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
H, ROW, OK, RK, BELOW, STAND = [], [], [], [], [], []
for call in (0, 2, 3):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    non = (t["hidden"] > 0.05).sum(1)
    H.append(t["hidden"]); ROW.append(L["row"]); OK.append(valid & L["ok"] & (non >= 20)); RK.append(rk); BELOW.append(L["below"]); STAND.append(stand)
h, row, ok, rk, below, stand = (np.concatenate(v) for v in (H, ROW, OK, RK, BELOW, STAND))
th = 0.5
on = lambda m: (h[m] > th).mean(0)
r5, r6, r79 = ok & (rk >= 0) & (row == 5), ok & (rk >= 0) & (row == 6), ok & (rk >= 0) & (row >= 7)
r4, r13 = ok & (rk >= 0) & (row == 4), ok & (rk >= 0) & (row <= 3)
n13, n46, n79 = ok & (rk < 0) & (row <= 3), ok & (rk < 0) & (row >= 4) & (row <= 6) & ~below, ok & (rk < 0) & (row >= 7) & ~below
st = ok & stand
print("n:", [int(m.sum()) for m in (r5, r6, r79, r4, r13, n13, n46, n79, st)])
score = np.minimum(on(r5), on(r6)) - np.maximum.reduce([on(n13), on(n46), on(n79), on(st)])
print("unit | rising: row5 row6 rows7-9 row4 rows1-3 | not rising: rows1-3 rows4-6 rows7-9 standing | mean act rise5 / notrise1-3")
for u in np.argsort(-score)[:20]:
    print(f"{u:4d} |  {on(r5)[u]:.2f} {on(r6)[u]:.2f} {on(r79)[u]:.2f} {on(r4)[u]:.2f} {on(r13)[u]:.2f} |  {on(n13)[u]:.2f} {on(n46)[u]:.2f} {on(n79)[u]:.2f} {on(st)[u]:.2f} | {h[r5, u].mean():5.2f} {h[n13, u].mean():5.2f}")
cur = [277, 289, 254, 503, 469, 402, 318, 113]
S = h[:, cur].sum(1)
print("coverage (sum > 3) of 277 289 254 503 469 402 318 113:", " ".join(f"{nm} {np.mean(S[m] > 3):.2f}" for nm, m in (("rise5", r5), ("rise6", r6), ("rise7-9", r79), ("rise4", r4), ("rise1-3", r13), ("notrise1-3", n13), ("notrise4-6", n46), ("notrise7-9", n79), ("stand", st))))
