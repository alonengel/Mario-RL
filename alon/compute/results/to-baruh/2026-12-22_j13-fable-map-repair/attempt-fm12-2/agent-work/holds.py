"""A-rate of a candidate head on the rising decisions of the main jumps of the level, place by place and by the
number of the rising decision (#0 = first). Recorded states of calls 0, 2, 3; no game is played."""
import sys

import numpy as np

from conv import head
from phases import setup

PLACES = (("pipe1 400-470", 395, 470), ("pipe2 545-630", 545, 630), ("pipe3 690-740", 690, 740), ("pipe4 835-905", 835, 905),
          ("pit1 1060-1140", 1060, 1140), ("pit2 1330-1430", 1330, 1430), ("stairs1 2120-2200", 2120, 2200),
          ("valley 2200-2235", 2200, 2235), ("stairs2 2325-2405", 2325, 2405), ("stair2 top 2405-2450", 2405, 2450),
          ("last pipe 2800-2880", 2800, 2880), ("last stairs 2880-3050", 2880, 3050))
A = [2, 4, 5, 7, 9]


def holds(w, title, calls=(0, 2, 3)):
    print(f"--- {title}")
    for name, lo, hi in PLACES:
        num = np.zeros(6)
        den = np.zeros(6)
        for call in calls:
            f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
            q, _ = head(w, f)
            isA = np.isin(q.argmax(1), A)
            x = t["x_before"]
            ok = valid & L["ok"]
            for k in range(6):
                m = ok & (x >= lo) & (x <= hi) & ((rk == k) if k < 5 else (rk >= 5))
                num[k] += isA[m].sum()
                den[k] += m.sum()
        s = " ".join(f"#{k} {num[k] / den[k]:.2f}({int(den[k])})" if den[k] >= 4 else f"#{k}  -- " for k in range(6))
        print(f"   {name:22s} {s}")


if __name__ == "__main__":
    from make4 import build, A_ACTIONS
    base = dict(np.load("base.npz"))
    holds(base, "baseline network")
    holds(build([277, 289, 254, 503, 469, 402, 318, 113, 141]), "step 2")
    holds(build([277, 503, 402, 318, 113, 46, 118]), "candidate: 277 503 402 318 113 46 118")
    holds(build([277, 289, 503, 402, 318, 113, 46, 118]), "candidate + 289")
