"""Design: let go of A when Mario is about to land with an enemy ahead (units 337, 218, 150, 162, ...).
Offline A-rates by situation for candidate heads; states of calls 0, 2, 3, 4."""
import numpy as np

from conv import head
from make5 import build as build5
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A = [2, 4, 5, 7, 9]
DATA = []
for call in (0, 2, 3, 4):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    non = (t["hidden"] > 0.05).sum(1)
    pic = t["picture"]
    n = len(pic)
    near = np.zeros(n, bool)
    for i in range(n):
        r, c = L["row"][i], L["col"][i]
        if r >= 0:
            near[i] = (pic[i][max(r - 1, 0):11, c + 1:c + 6] == 2).any()
    DATA.append((f, valid & L["ok"] & (non >= 20), L, rk, stand, prel | prel2, near))


def rates(w, title):
    num = {}
    for f, ok, L, rk, stand, pre, near in DATA:
        q, _ = head(w, f)
        isA = np.isin(q.argmax(1), A)
        groups = {
            "air r8-9 enemy": ok & ~L["below"] & (rk < 0) & near & (L["row"] >= 8),
            "air r<8 enemy": ok & ~L["below"] & (rk < 0) & near & (L["row"] < 8),
            "pre-landing enemy": ok & pre & near & (rk < 0),
            "pre-landing no enemy": ok & pre & ~near & (rk < 0),
            "stand enemy<=2": ok & stand & (L["edist"] <= 2),
            "stand enemy 3-5": ok & stand & (L["edist"] >= 3) & (L["edist"] <= 5),
            "stand no enemy": ok & stand & ~near,
            "rise #0": ok & (rk == 0), "rise #1-3": ok & (rk >= 1) & (rk <= 3),
        }
        for k, m in groups.items():
            a, b = num.get(k, (0, 0))
            num[k] = (a + isA[m].sum(), b + m.sum())
    print(f"{title:34s} " + " | ".join(f"{k} {a / b:.2f}" for k, (a, b) in num.items()))


w5 = build5()
rates(dict(np.load("base.npz")), "baseline network")
rates(w5, "step 5")
for units, v in (([337, 218, 150], 0.5), ([337, 218, 150], 1.0), ([337, 218, 150, 162], 0.5), ([337, 218, 150, 162], 1.0), ([337, 218, 150, 162, 181, 506], 0.7), ([337, 218, 150, 162, 475, 279], 0.5)):
    w = {k: x.copy() for k, x in w5.items()}
    for u in units:
        w["8.weight"][A, u] -= np.float32(v)
    rates(w, f"veto {units} {v}")
