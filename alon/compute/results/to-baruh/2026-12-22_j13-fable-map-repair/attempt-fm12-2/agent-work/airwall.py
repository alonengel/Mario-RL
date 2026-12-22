"""Units on just before landing in front of a wall, off when standing in front of a wall and off while rising.
Also: which units push for A in the first situation? Awake states of calls 0, 2, 3, 4, 5."""
import numpy as np

from design6b import DATA
from make5 import build as build5

np.set_printoptions(linewidth=220, precision=2, suppress=True)
w5 = build5()
W8 = w5["8.weight"]
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
dA = W8[A].max(0) - W8[N].max(0)
dAm = W8[A].mean(0) - W8[N].mean(0)
H, T, S, R, S0 = [], [], [], [], []
for f, ok, L, rk, stand, prel, prel2, near, wall, pit, t in DATA:
    h = t["hidden"]
    H.append(h)
    T.append(ok & (prel | prel2) & (rk < 0) & (wall <= 3))
    S.append(ok & stand & (wall <= 2))
    S0.append(ok & stand & (L["edist"] <= 3))
    R.append(ok & (rk >= 0))
h, tgt, st, rise, st_en = np.concatenate(H), np.concatenate(T), np.concatenate(S), np.concatenate(R), np.concatenate(S0)
print("n: pre-landing before a wall", tgt.sum(), " standing before a wall", st.sum(), " standing enemy<=3", st_en.sum(), " rising", rise.sum())
th = 0.5
on = lambda m: (h[m] > th).mean(0)
score = on(tgt) - np.maximum.reduce([on(st), on(rise), on(st_en)])
print("unit | on: pre-landing-wall  standing-wall  standing-enemy  rising | mean act pre-landing-wall | mean dA")
for u in np.argsort(-score)[:16]:
    print(f"{u:4d} |   {on(tgt)[u]:.2f}   {on(st)[u]:.2f}   {on(st_en)[u]:.2f}   {on(rise)[u]:.2f} | {h[tgt, u].mean():5.2f} | {dAm[u]:+.2f}")
print("\nunits that push for A before landing at a wall (mean activation * mean dA):")
con = h[tgt].mean(0) * dAm
for u in np.argsort(-con)[:12]:
    print(f"{u:4d}: contribution {con[u]:+.2f}  on-rate there {on(tgt)[u]:.2f}  standing-wall {on(st)[u]:.2f}  mean act there {h[tgt, u].mean():.2f} vs standing-wall {h[st, u].mean():.2f}")
