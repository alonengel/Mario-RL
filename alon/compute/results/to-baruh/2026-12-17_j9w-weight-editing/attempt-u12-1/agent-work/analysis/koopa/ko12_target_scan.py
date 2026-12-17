"""Thresholded-copy scan for the 5 Koopa F2 deaths, three target sets:
  LAND : the first A-held ground row in front of the Koopa (c2e21 s218, c4e4 s198, c4e24 s342, c5e4 s209, c5e10 s219)
  PRE  : the last falling decision before it (s217, s197, s341, s208, s218)
  NEXT : the decision after the landing (s219, s199, s343, s210, s220)
Protected rows: every try4 take-off (TOFF) and k1-k3 hold (K13) in calls 0-5.
Per unit: max target value, min target value, protected max; the number of target rows above the protected max
(i.e. coverable by a threshold that fires at no protected row). Top 12 units per set by the number covered, then margin.
Also the values of units 122 129 93 26 159 382 at every target row.
Usage: python work/analysis/koopa/ko12_target_scan.py > work/analysis/koopa/out_ko12_target_scan.txt
"""
import numpy as np
from kolib import HERE

S = dict(np.load(HERE / "sets.npz"))
pre = S["pre"].astype(np.float64)
live = np.flatnonzero((pre > 0).mean(0) > 0.001)
live = np.array([u for u in live if u not in (0, 1, 2, 4, 5, 6, 7, 10, 11, 12, 13)])
P = S["TOFF"].astype(bool) | S["K13"].astype(bool)


def r(c, e, s):
    m = np.flatnonzero((S["call"] == c) & (S["ep"] == e) & (S["step"] == s))
    return int(m[0]) if len(m) else None


G = [(2, 21, 218), (4, 4, 198), (4, 24, 342), (5, 4, 209), (5, 10, 219)]
sets = {"LAND": [r(c, e, s) for c, e, s in G], "PRE": [r(c, e, s - 1) for c, e, s in G],
        "NEXT": [r(c, e, s + 1) for c, e, s in G]}
for name, rows in sets.items():
    rows = [p for p in rows if p is not None]
    print(f"\n=== {name}: rows " + ", ".join(f"c{S['call'][p]}e{S['ep'][p]}s{S['step'][p]} (dK {S['dK'][p]:+.0f}, "
                                          f"ft {S['feet'][p]})" for p in rows))
    res = []
    for u in live:
        v = pre[:, u]
        mp = v[P].max()
        t = v[rows]
        res.append(((t > mp).sum(), t.max() - mp, u, t, mp))
    res.sort(key=lambda z: (-z[0], -z[1]))
    print("unit  covered  best-margin  protected-max | target values")
    for n, m, u, t, mp in res[:12]:
        print(f"{u:4d} {n:5d} {m:+9.2f} {mp:+9.2f} | " + " ".join(f"{x:+6.1f}" for x in t))
    for u in (122, 129, 93, 26, 159, 382):
        v = pre[:, u]
        print(f"  unit {u:3d}: protected max {v[P].max():+6.1f}; targets " + " ".join(f"{x:+6.1f}" for x in v[rows]))
