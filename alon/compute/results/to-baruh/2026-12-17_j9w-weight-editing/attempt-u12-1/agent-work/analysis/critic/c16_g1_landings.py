"""Unit 139 in the first-Goomba zone (x 200-330), calls 0-3: every row with pre139 >= 6, with state, A held before,
try2 greedy without unit 10 and a_pref, so the trade-off of a lower threshold can be read off (no search: the table
just lists the rows; the release rule is: unit 10 flips a row if 2.0 * (pre139 - T) > the R+B gap).
Also lists the A-held landings after an early hop (target pattern) in all calls with their pre139.
Usage: python work/analysis/critic/c16_g1_landings.py"""
import numpy as np

from crlib import load, nets, SH, HA

w = nets()["try2"]
W9 = w["9.weight"].astype(np.float64)
seen = set()
rows = []
for c in (0, 1, 2, 3):
    d = load(c)
    pre = d["pre2"].astype(np.float64)
    Q = d["Q_try2"].astype(np.float64)
    h10 = np.maximum(pre[:, 10], 0)
    Q0 = Q - h10[:, None] * W9[:, 10][None, :]
    m = np.flatnonzero((d["x_before"] >= 200) & (d["x_before"] < 330) & (pre[:, 139] >= 6))
    for i in m:
        key = (int(d["episode"][i]), int(d["step"][i]), round(float(pre[i, 139]), 2))
        if key in seen:
            continue
        seen.add(key)
        g0 = Q0[i].argmax()
        oth = Q0[i].copy()
        oth[3] = -np.inf
        gap = oth.max() - Q0[i, 3]
        ap = Q0[i, HA].max() - Q0[i, ~HA].max()
        st = "gnd" if d["on_ground"][i] else ("asc" if d["ascending"][i] else ("desc" if d["descending"][i] else "air"))
        rows.append((pre[i, 139], c, int(d["episode"][i]), int(d["step"][i]), int(d["x_before"][i]), st,
                     int(d["mario_row_bottom"][i]), int(d["a_held_prev"][i]), SH[g0], ap, gap,
                     SH[d["action"][i]] + ("*" if d["random"][i] else ""), int(d["ep_max"][i])))
rows.sort(key=lambda r: -r[0])
print("pre139  call ep step   x  state feet prevA  greedy(no u10) aPref  RB-gap  took  epmax   T at which u10 flips it")
for r in rows:
    pre, c, ep, st_, x, st, feet, pa, g0, ap, gap, took, mx = r
    tflip = pre - gap / 2.0 if g0 != "RB" else float("nan")
    print(f"{pre:6.2f}  c{c} ep{ep:2d} s{st_:3d} x{x:4d} {st:4s} {feet:3d} {pa:4d}   {g0:>4s}  {ap:+6.2f} {gap:6.2f}  "
          f"{took:>4s} {mx:5d}   {tflip:6.2f}")
