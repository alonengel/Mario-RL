"""Design: let go of A before landing. Candidate veto units; how many intended jumps on the ground would be lost?
States of calls 0, 2, 3, 4, 5 (awake)."""
import sys

import numpy as np

from conv import head
from make5 import build as build5
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A = [2, 4, 5, 7, 9]
DATA = []
for call in (0, 2, 3, 4, 5):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    non = (t["hidden"] > 0.05).sum(1)
    pic = t["picture"]
    n = len(pic)
    near = np.zeros(n, bool)
    wall = np.full(n, 99)
    pit = np.full(n, 99)
    for i in range(n):
        r, c = L["row"][i], L["col"][i]
        if r < 0:
            continue
        near[i] = (pic[i][max(r - 1, 0):11, c + 1:c + 6] == 2).any()
        s = np.flatnonzero(pic[i][r, c + 1:] == 1)
        if len(s):
            wall[i] = s[0] + 1
        if r + 1 <= 12:
            s = np.flatnonzero(pic[i][r + 1, c + 1:] != 1)
            if len(s):
                pit[i] = s[0] + 1
    DATA.append((f, valid & L["ok"] & (non >= 20), L, rk, stand, prel, prel2, near, wall, pit, t))


def rates(w, title):
    num = {}
    for f, ok, L, rk, stand, prel, prel2, near, wall, pit, t in DATA:
        q, _ = head(w, f)
        isA = np.isin(q.argmax(1), A)
        groups = {
            "lands next": ok & prel & (rk < 0), "lands in 2": ok & prel2 & (rk < 0),
            "lands next, enemy": ok & prel & near & (rk < 0), "lands next, wall<=3": ok & prel & (rk < 0) & (wall <= 3),
            "stand enemy<=2": ok & stand & (L["edist"] <= 2), "stand enemy 3-5": ok & stand & (L["edist"] >= 3) & (L["edist"] <= 5),
            "stand wall<=2": ok & stand & (wall <= 2), "stand pit<=2 (row 10)": ok & stand & (pit <= 2) & (L["row"] == 10),
            "stand high (row<10)": ok & stand & (L["row"] < 10),
            "stand nothing": ok & stand & ~near & (wall > 4) & (pit > 4),
            "rise #0": ok & (rk == 0), "rise #1-3": ok & (rk >= 1) & (rk <= 3),
        }
        for k, m in groups.items():
            a, b = num.get(k, (0, 0))
            num[k] = (a + isA[m].sum(), b + m.sum())
    print(f"{title:40s} " + " | ".join(f"{k} {a / b:.2f}" for k, (a, b) in num.items()))


if __name__ == "__main__":
    w5 = build5()
    rates(dict(np.load("base.npz")), "baseline network")
    rates(w5, "step 5")
    E = [337, 218, 150, 162]
    N = [316, 401, 125, 50, 463]
    for name, units, v in (("enemy-air 4 units 0.5", E, 0.5), ("enemy-air 4 units 1.0", E, 1.0), ("no-enemy-air 5 units 0.3", N, 0.3), ("both 0.5 / 0.3", None, None), ("426 x3 (-0.09)", None, None)):
        w = {k: x.copy() for k, x in w5.items()}
        if name.startswith("both"):
            for u in E:
                w["8.weight"][A, u] -= np.float32(0.5)
            for u in N:
                w["8.weight"][A, u] -= np.float32(0.3)
        elif name.startswith("426"):
            w["8.weight"][A, 426] -= np.float32(0.06)
        else:
            for u in units:
                w["8.weight"][A, u] -= np.float32(v)
        rates(w, name)
