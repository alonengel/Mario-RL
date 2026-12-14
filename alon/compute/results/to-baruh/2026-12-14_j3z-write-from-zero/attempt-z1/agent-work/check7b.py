"""Check that network 7 computes the rules I meant (plain-numpy version of the same rules) on recorded maps, and
show what it would have decided at the recorded moments.   check2.py NET.npz CALL [CALL ...]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from netlib import run_forward, stacks_from_trace

AIR_ZONE, LEDGE_ZONE, CEILING = (2, 3, 4, 5), (0, 1, 2, 3), False
COLS, EMERGENCY = range(2, 14), (1, 2, 3)
HIGH_ZONE = (0, 1, 2, 3, 4, 5)
AIR_HIGH_ZONE = (0, 1, 2, 3, 4, 5, 6)
BOUNCE = (1, 2)


def feet(p):
    return [(y, x) for y in range(13) for x in range(16) if p[y, x] == 3 and not (y + 1 < 13 and p[y + 1, x] == 3)]


def solid(p, y, x):
    return 0 <= y < 13 and 0 <= x < 16 and p[y, x] == 1


def enemy(p, y, x):
    return 0 <= y < 13 and 0 <= x < 16 and p[y, x] == 2


def ground(p, x):  # ground row present in column x (off the map counts as ground)
    return x > 15 or solid(p, 11, x)


def rules(maps):
    new, prev, prev2, prev3 = maps[3], maps[2], maps[1], maps[0]
    f3, f2, f1, f0 = feet(new), feet(prev), feet(prev2), feet(prev3)
    air = lambda p, f: sum(1 for (y, x) in f if not solid(p, y + 1, x))
    airv = lambda p, f: sum(1 for (y, x) in f if not solid(p, y + 1, x) and not solid(p, y + 1, x - 1))
    row = lambda f: sum(y for (y, x) in f)
    a3, a2, v3 = air(new, f3), air(prev, f2), airv(new, f3)
    r = {}
    r["wadj"] = sum(1 for (y, x) in f3 if solid(new, y, x + 1))
    r["wdiag"] = sum(1 for (y, x) in f3 if not solid(new, y + 1, x) and solid(new, y + 1, x + 1))
    r["land_2rows"] = max(0, 30 * (a2 - a3) - 30 + row(f3) - row(f2) - 1)
    r["land_0rows"] = max(0, 30 * (a2 - a3) - 30 + 1 - (row(f3) - row(f2)))
    r["land_short"] = max(0, 30 * (a2 - a3) - 30 + 2 - (row(f3) - row(f1)))
    r["notasc"] = max(0, 4 * row(f3) - 2 * row(f2) - row(f1) - row(f0) + 1 + 60 * (v3 - 1))
    pg = 0
    for (y, m) in f3:
        for (y2, m2) in f2:
            if abs(m - m2) <= 1:
                pg += max(0, 1 - int(ground(new, m + 1)) + 1 - int(ground(prev, m2 + 1)) - 1 - 3 * a3)
    r["pg"] = pg
    r["pao"] = sum(max(0, 1 + a3 - int(solid(new, 11, m)) - 1) for (y, m) in f3)
    r["paa"] = sum(max(0, 2 * (y >= 6) + 2 * a3 - int(ground(new, m + 1)) - int(ground(new, m + 2)) - 2) for (y, m) in f3)
    pat1 = pat2 = pa3 = pat3 = 0
    was_on_top = 20 * sum(1 for (y, x) in f2 if y == 6) - 20 * a2
    for (y, m) in f3:
        if m not in COLS:
            continue
        pat1 += max(0, 20 * (y == 5) + was_on_top - 40 + 3 - sum(int(ground(new, m + d)) for d in (0, 1, 2)))
        pat2 += max(0, 2 * (y <= 5) + 2 * a3 - int(ground(new, m + 1)) - int(ground(new, m + 2)) - 2)
        if m + 3 <= 15:
            pat3 += max(0, 20 * (y <= 5) + 20 * a3 - 41 - int(solid(new, 11, m + 3)) + int(solid(new, 11, m + 2))
                        + int(solid(prev2, 11, m + 3)))
        if m + 5 <= 15:
            pa3 += max(0, 20 * (7 <= y <= 10) + 20 * a3 - 40 - int(solid(new, 11, m + 3)) + int(solid(new, 11, m + 5)))
    r["pat1"], r["pat2"], r["pa3"], r["pat3"] = pat1, pat2, pa3, pat3
    eng = ena = 0
    for (y, m) in f3:
        if m not in COLS:
            continue
        s = 20 - 20 * a3 - 20 + 4 * enemy(new, y, m + 1) + 4 * enemy(new, y, m + 2) + enemy(new, y, m + 3)
        if CEILING:
            s -= sum(int(solid(new, y - 3, m + d)) for d in (0, 1, 2))
        s += 4 * sum(int(enemy(new, rr, m + d)) for rr in range(y + 1, 13) for d in (LEDGE_ZONE if rr < y + 4 else HIGH_ZONE))
        eng += max(0, s)
        s = 20 + 20 * v3 - 40 + sum(int(enemy(new, rr, m + d)) for rr in range(y, 13) for d in (AIR_ZONE if rr < y + 4 else AIR_HIGH_ZONE))
        ena += max(0, s)
    r["eng"], r["ena"] = eng, ena
    a1 = air(prev2, f1)
    was9 = 20 * sum(1 for (y, x) in f1 if y == 9)
    above8 = 20 * sum(1 for (y, x) in f0 if y <= 8)
    r["retry"] = sum(max(0, 20 * (y == 10) + 20 * a1 - 20 * a2 - 20 * a3 + was9 + above8 - 80
                         + sum(int(enemy(prev, 10, m + d)) for d in EMERGENCY)) for (y, m) in f2 if m in COLS)
    prev9 = 20 * sum(1 for (y, x) in f2 if y == 9)
    was9_0 = 20 * sum(1 for (y, x) in f0 if y == 9)
    r["emb"] = sum(max(0, 20 * (y == 10) + 20 * a2 - 20 * a3 + prev9 + was9 - 80
                       + sum(int(enemy(new, 10, m + d)) for d in BOUNCE)) for (y, m) in f3 if m in COLS)
    r["retryb"] = sum(max(0, 20 * (y == 10) + 20 * a1 - 20 * a2 - 20 * a3 + was9 + was9_0 - 80
                          + sum(int(enemy(prev, 10, m + d)) for d in BOUNCE)) for (y, m) in f2 if m in COLS)
    a0 = air(prev3, f0)
    r["retry3"] = sum(max(0, 20 * (y == 10) + 20 * a0 - 20 * a1 - 20 * a2 - 20 * a3 + above8 - 60
                          + sum(int(enemy(prev, 10, m + d)) for d in EMERGENCY)) for (y, m) in f2 if m in COLS)
    d = -0.5 + r["wadj"] + r["wdiag"] + r["pg"] + r["pao"] + r["paa"] + r["pat1"] + r["pat2"] + r["pa3"] + r["pat3"] \
        + r["eng"] + r["ena"] - 100 * (r["land_2rows"] + r["land_0rows"] + r["land_short"] + r["notasc"]) \
        - 200 * r["retry"] + 200 * r["emb"] - 200 * r["retryb"] - 200 * r["retry3"]
    return d, r


if __name__ == "__main__":
    w = dict(np.load(sys.argv[1]))
    for call in sys.argv[2:]:
        maps, idx, t = stacks_from_trace(f"log/calls/{call}/trace.npz")
        q, h = run_forward(w, maps)
        dq = q[:, 1] - q[:, 0]
        ref = [rules(m) for m in maps]
        refd = np.array([d for d, _ in ref])
        tot = {}
        for _, rr in ref:
            for k, v in rr.items():
                tot[k] = tot.get(k, 0) + (v > 0)
        old = t["q"][idx, 1] - t["q"][idx, 0]
        print(f"call {call}: {len(maps)} stacks | max |network - rules| = {np.abs(dq - refd).max():.4f} | "
              f"jump decisions {int((dq > 0).sum())} | same sign as the recorded network on "
              f"{100 * np.mean((dq > 0) == (old > 0)):.1f}% | hidden units ever active {int((h > 0).any(0).sum())}")
        print("   stacks where each rule is on:", tot)
