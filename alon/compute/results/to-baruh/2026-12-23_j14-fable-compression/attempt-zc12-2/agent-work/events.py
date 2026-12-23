"""Compact per-game story of a scoring call (statistics for understanding only).

usage: events.py CALL [x_from]
Per game: the jumps as  takeoff_x(scroll)>hold>landing_x , 'w' = stood still (number of decisions), then how it ended.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "work")
from util import load_trace

call = int(sys.argv[1])
x_from = int(sys.argv[2]) if len(sys.argv) > 2 else 0
t = load_trace(call)
tr = dict(np.load(f"work/track_{call:03d}.npz"))
s = np.load(f"work/scroll_{call:03d}.npy")
res = json.load(open(f"log/calls/{call:03d}/result.json"))
ep, x, a, rnd, r = t["episode"], t["x_before"], t["action"], t["random"], tr["row"]
A = np.isin(a, [2, 4, 5, 7, 9])
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
print("max_x sorted:", sorted(e["max_x"] for e in res["episodes"]))
for e in range(len(res["episodes"])):
    idx = np.flatnonzero(ep == e)
    info = res["episodes"][e]
    out = []
    k = 1
    still = 0
    while k < len(idx):
        i, j = idx[k], idx[k - 1]
        if x[i] == x[j] and not (A[i] and not A[j]):
            still += 1
            k += 1
            continue
        if still >= 4 and x[i] >= x_from:
            out.append(f"w{still}@{x[j]}")
        still = 0
        if A[i] and not A[j] and x[i] >= x_from:
            # a press: count the hold, find where A is released, and where x stops rising in height terms
            h = 0
            while k + h < len(idx) and A[idx[k + h]]:
                h += 1
            # landing: first later decision with the same tracked row as at the press (if tracked)
            land = None
            if r[i] >= 0:
                for q in range(k + 2, min(k + 22, len(idx))):
                    if r[idx[q]] >= r[i] - 0 and r[idx[q]] >= 0 and r[idx[q - 1]] >= 0 and r[idx[q]] >= r[idx[q - 1]] and r[idx[q]] == r[i]:
                        land = x[idx[q]]
                        break
            rise = r[i] >= 0 and k + 1 < len(idx) and r[idx[k + 1]] >= 0 and r[idx[k + 1]] < r[i]
            mark = "" if rise else "~"      # ~ : no jump started (A pressed in the air or held)
            out.append(f"{x[i]}({s[i]:.0f}){mark}>{h}{'*' if rnd[i] else ''}>{land if land is not None else '?'}")
            k += max(h, 1)
            continue
        k += 1
    if still >= 4:
        out.append(f"w{still}@{x[idx[-1]]}")
    print(f"ep {e:2d} k{info['start_steps']:2d} len {info['length']:4d} max {info['max_x']:4d} {info['end'][:4]} | " + " ".join(out))
