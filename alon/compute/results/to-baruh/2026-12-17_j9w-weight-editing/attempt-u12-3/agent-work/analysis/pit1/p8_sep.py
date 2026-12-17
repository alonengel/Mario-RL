"""Separability of ground vs air rows in the pit-1 approach (x 990-1110), both calls: candidate units per row,
grouped by phase. Prints per-row values and per-(phase, x-bin) summaries. python work/analysis/pit1/p8_sep.py"""
import numpy as np

from p5_groups import D
from pitcommon import NAMES, SHORT
from pitcommon2 import H

U = [432, 370, 37, 137, 382, 322, 349, 463, 335, 70, 153, 429, 447, 20, 230, 89, 448, 228]
HC = {0: H(0), 1: H(1)}
recs = []
for call in (1, 0):
    d = D(call)
    Hc = HC[call]
    for i in d["rows"]:
        if call == 0 and d["ep"][i] == 9:
            continue
        x = d["x"][i]
        if not (990 <= x <= 1110) or int(i) not in Hc["pos"]:
            continue
        j = Hc["pos"][int(i)]
        recs.append((d["phase"][i], x, call, d["ep"][i], SHORT[NAMES[d["act"][i]]] + ("*" if d["rnd"][i] else ""),
                     int(d["prevA"][i]), Hc["q"][j].max(), Hc["h"][j][U]))
print("ph    x c  ep act  pA  Qmax |" + "".join(f" u{u:<4d}" for u in U))
for ph in "GUAD":
    rs = sorted([r for r in recs if r[0] == ph], key=lambda r: r[1])
    for r in rs:
        print(f"{r[0]}  {r[1]:5d} {r[2]} {r[3]:3d} {r[4]:4s} {r[5]}  {r[6]:5.1f} |" + "".join(f" {v:5.1f}" for v in r[7]))
print("\nsummary: mean (fraction > 0) per phase and x bin")
bins = [(990, 1030), (1030, 1060), (1060, 1080), (1080, 1092), (1092, 1111)]
for ph in ("G", "UAD"):
    for a, b in bins:
        rs = [r for r in recs if r[0] in ph and a <= r[1] < b]
        if not rs:
            continue
        M = np.array([r[7] for r in rs])
        print(f"{ph:3s} {a}-{b} n{len(rs):3d} |" + "".join(f" {M[:, k].mean():4.1f}/{(M[:, k] > 0).mean():.1f}" for k in range(len(U))))
