"""Design of step 7: the second staircase. Variants: unit 118 out of the rising group; veto through unit 469."""
import numpy as np

from conv import head
from design6b import rates
from holds import PLACES
from make6 import build as build6
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
NOTBACK = [2, 4, 5]
CALLS = (4, 5, 6)


def variant(no118=False, v469=0.0, c118=None):
    w = build6()
    if no118:
        w["8.weight"][NOTBACK, 118] -= np.float32(0.6)
    if c118 is not None:
        w["8.weight"][NOTBACK, 118] += np.float32(c118 - 0.6)
    w["8.weight"][A, 469] -= np.float32(v469)
    return w


def show(w, title):
    print(f"--- {title}")
    # holds by place
    for name, lo, hi in PLACES:
        if not any(k in name for k in ("pipe2", "pipe3", "pipe4", "pit1", "pit2", "stairs1", "valley", "stairs2", "stair2 top", "last")):
            continue
        num, den = np.zeros(6), np.zeros(6)
        for call in CALLS:
            f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
            q, _ = head(w, f)
            isA = np.isin(q.argmax(1), A)
            x = t["x_before"]
            for k in range(6):
                m = valid & L["ok"] & (x >= lo) & (x <= hi) & ((rk == k) if k < 5 else (rk >= 5))
                num[k] += isA[m].sum(); den[k] += m.sum()
        print(f"   {name:22s} " + " ".join(f"#{k} {num[k] / den[k]:.2f}({int(den[k])})" if den[k] >= 4 else f"#{k}  -- " for k in range(6)))
    # second staircase, rows 6 and 5, and pipe 2 row 5 margins
    r6 = r5 = n6 = n5 = 0
    p2 = []
    for call in CALLS:
        f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
        q, _ = head(w, f)
        isA = np.isin(q.argmax(1), A)
        mA = q[:, A].max(1) - q[:, N].max(1)
        x = t["x_before"]
        m6 = valid & (x >= 2372) & (x <= 2396) & (L["row"] == 6) & (L["drow"] < 0) & (rk >= 3)
        m5 = valid & (x >= 2385) & (x <= 2408) & (L["row"] == 5) & (L["drow"] < 0) & (rk >= 4)
        r6 += isA[m6].sum(); n6 += m6.sum(); r5 += isA[m5].sum(); n5 += m5.sum()
        p2.append(mA[valid & (x >= 595) & (x <= 632) & (L["row"] == 5) & (L["drow"] < 0)])
    p2 = np.concatenate(p2)
    print(f"   second staircase, jump from the floor: A in row 6: {r6}/{n6}, A in row 5: {r5}/{n5}   |   pipe 2 row 5 margin pct [2, 10, 50]: {np.percentile(p2, [2, 10, 50])}, below +1: {np.mean(p2 < 1):.2f}")
    rates(w, "   " + title)


show(build6(), "step 6")
show(variant(no118=True), "118 out")
show(variant(no118=True, v469=0.15), "118 out, veto 469 0.15")
show(variant(no118=True, v469=0.3), "118 out, veto 469 0.3")
show(variant(v469=0.3), "veto 469 0.3 (118 stays)")
