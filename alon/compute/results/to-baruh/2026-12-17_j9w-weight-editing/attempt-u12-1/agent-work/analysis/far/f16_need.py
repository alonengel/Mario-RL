"""Push sizes a release edit would need at the far F2 deaths (step 3, exact from cache3).
For each F2 death: the last falling decision (FALL), the A-held landing (LAND), the next decision (LAND+1):
greedy, Q[greedy] - Q[R+B] (= push on R+B needed to turn the decision into a release with R+B),
Q[greedy] - best non-A Q (= push needed against all A actions), a_pref, qmax.
Usage: python work/analysis/far/f16_need.py
"""
import numpy as np
from farlib import load, HERE, short, A_ACT, NONA_ACT

CASES = {"c4 e4 (Koopa)": (4, 4, 197), "c4 e24 (Koopa)": (4, 24, 341), "c2 e21 (Koopa)": (2, 21, 217),
         "c0 e2 (pair 1800)": (0, 2, 411), "c2 e24 (pair 1984)": (2, 24, 363)}
for name, (call, e, s_fall) in CASES.items():
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache3_{call:03d}.npz"))
    rows = c["rows"]
    print(f"--- {name}")
    for lab, s in (("FALL", s_fall), ("LAND", s_fall + 1), ("LAND+1", s_fall + 2), ("LAND+2", s_fall + 3)):
        i = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))
        if not len(i):
            continue
        i = i[0]
        k = np.searchsorted(rows, i)
        q = c["q3"][k].astype(np.float64)
        g = int(q.argmax())
        rb = q[g] - q[3]
        na = q[g] - q[NONA_ACT].max()
        ap = q[A_ACT].max() - q[NONA_ACT].max()
        print(f"   {lab:7s} s{s} x{tr['x_before'][i]} ft{z['mario_row_bottom'][i]} greedy {short(g):>3s} "
              f"Q[g]-Q[RB] {rb:5.2f}  Q[g]-best nonA {na:5.2f}  a_pref {ap:+6.2f}  qmax {q.max():6.1f} "
              f"(recorded {short(tr['action'][i])}{'*' if tr['random'][i] else ''})")
