"""Check that network 2 computes the rules I meant (plain-numpy version of the same rules) on recorded maps, and
show what it would have decided at the recorded moments.   check2.py NET.npz CALL [CALL ...]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from netlib import run_forward, stacks_from_trace

AIR_ZONE, LEDGE_ZONE, CEILING = (2, 3, 4), (0, 1, 2, 3), True


def feet(p):
    return [(y, x) for y in range(13) for x in range(16) if p[y, x] == 3 and not (y + 1 < 13 and p[y + 1, x] == 3)]


def solid(p, y, x):
    return 0 <= y < 13 and 0 <= x < 16 and p[y, x] == 1


def enemy(p, y, x):
    return 0 <= y < 13 and 0 <= x < 16 and p[y, x] == 2


def ground(p, x):  # ground row present in column x (off the map counts as ground)
    return x > 15 or solid(p, 11, x)


def rules(maps):
    new, prev, prev2 = maps[3], maps[2], maps[1]
    f3, f2, f1 = feet(new), feet(prev), feet(prev2)
    air = lambda p, f: sum(1 for (y, x) in f if not solid(p, y + 1, x))
    airv = lambda p, f: sum(1 for (y, x) in f if not solid(p, y + 1, x) and not solid(p, y + 1, x - 1))
    row = lambda f: sum(y for (y, x) in f)
    a3, a2, v3, v2 = air(new, f3), air(prev, f2), airv(new, f3), airv(prev, f2)
    r = {}
    r["wadj"] = sum(1 for (y, x) in f3 if solid(new, y, x + 1))
    r["wdiag"] = sum(1 for (y, x) in f3 if not solid(new, y + 1, x) and solid(new, y + 1, x + 1))
    r["falling"] = max(0, row(f3) - row(f2) + 13 * (v3 - 1))
    r["landed1"] = max(0, 10 * (a2 - a3) - 9 - (row(f2) - row(f1)))
    r["landed2"] = max(0, a2 - a3 - v2)
    pg = 0
    for (y, m) in f3:
        for (y2, m2) in f2:
            if abs(m - m2) <= 1:
                pg += max(0, 1 - int(ground(new, m + 1)) + 1 - int(ground(prev, m2 + 1)) - 1)
    r["pg"] = pg
    r["pa"] = sum(max(0, 3 + 3 * a3 - sum(int(ground(new, m + d)) for d in (0, 1, 2)) - 3) for (y, m) in f3)
    eng = ena = 0
    for (y, m) in f3:
        s = 20 - 20 * a3 - 20 + 4 * enemy(new, y, m + 1) + 4 * enemy(new, y, m + 2) + enemy(new, y, m + 3)
        if CEILING:
            s -= sum(int(solid(new, y - 3, m + d)) for d in (0, 1, 2))
        s += 4 * sum(int(enemy(new, rr, m + d)) for rr in range(y + 1, 13) for d in LEDGE_ZONE)
        eng += max(0, s)
        s = 20 + 20 * a3 - 40 + sum(int(enemy(new, rr, m + d)) for rr in range(y, 13) for d in AIR_ZONE)
        ena += max(0, s)
    r["eng"], r["ena"] = eng, ena
    d = -0.5 + r["wadj"] + r["wdiag"] + r["pg"] + r["pa"] + r["eng"] + r["ena"] \
        - 100 * (r["falling"] + r["landed1"] + r["landed2"])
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
