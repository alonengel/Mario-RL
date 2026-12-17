"""Distance tuning of units to the nearest enemy ahead (call 0, offline).
Rows: playing (max Q >= 5) and stuck separately; Mario found; enemy = Goomba-like blob from u02_enemies.py.
Bins of e_ahead_dcol (enemy centre column minus Mario column, picture columns; 1 column = 3.05 screen px).
Prints mean activation per bin for the units with the largest enemy effect, plus the greedy action mix per bin.
Usage: python work/analysis/units/u11_enemy_tuning.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
G = np.load(HERE / "unit_groups.npz")
units = G["trained"]
H = tr["hidden"].astype(np.float32)
Q = tr["q"]
qmax = Q.max(1)
g = np.argmax(Q, 1)
ea = E["e_ahead_dcol"]
eb = E["e_behind_dcol"]
xb = tr["x_before"]
bins = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 22), (22, 30), (30, 45), (45, 90)]
for label, m0 in (("playing", (qmax >= 5) & z["found"]), ("playing, on ground", (qmax >= 5) & z["on_ground"]),
                  ("stuck", (qmax < 5) & z["found"])):
    none = m0 & np.isnan(ea) & np.isnan(eb)
    masks = [m0 & (ea >= a) & (ea < b) for a, b in bins]
    print(f"\n### {label}: rows per bin " + " ".join(f"[{a},{b}):{int(m.sum())}" for (a, b), m in zip(bins, masks)) +
          f" | no enemy on screen: {int(none.sum())}")
    if none.sum() == 0:
        continue
    base_ = H[none][:, units].mean(0)
    near = np.zeros(len(units))
    for m in masks[:4]:
        if m.sum() >= 5:
            near = np.maximum(near, H[m][:, units].mean(0) - base_)
    order = np.argsort(-near)[:14]
    print("unit   none | " + " ".join(f"[{a},{b})".rjust(7) for a, b in bins) + " | W9c R+A+B  R+B  R+A  noop")
    W9 = np.load(HERE / "dictionary.npz")["W9c"]
    for k in order:
        u = units[k]
        print(f"{u:4d} {base_[k]:6.2f} | " + " ".join(f"{H[m, u].mean():7.2f}" if m.sum() else "     - " for m in masks) +
              f" | {W9[4, k]:+.2f} {W9[3, k]:+.2f} {W9[2, k]:+.2f} {W9[0, k]:+.2f}")
    print("greedy action mix per bin (top 3):")
    for (a, b), m in zip(bins, masks):
        if m.sum() < 3:
            continue
        c = np.bincount(g[m], minlength=12) / m.sum()
        top = np.argsort(-c)[:3]
        print(f"  [{a},{b}): " + ", ".join(f"{NAMES[t]} {c[t]:.0%}" for t in top) +
              f" | median a_pref {np.median(z['a_pref'][m]):+.2f} | median qmax {np.median(qmax[m]):.1f} | x median {np.median(xb[m]):.0f}")
