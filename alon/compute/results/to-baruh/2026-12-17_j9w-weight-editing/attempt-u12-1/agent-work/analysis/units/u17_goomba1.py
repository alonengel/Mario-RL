"""First-Goomba approach (x 200-330, playing): fine distance tuning of the Goomba-related units, split by on ground /
airborne, plus what the network chooses. Usage: python work/analysis/units/u17_goomba1.py [UNITS comma list]"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

ul = [int(u) for u in sys.argv[1].split(",")] if len(sys.argv) > 1 else [122, 26, 129, 93, 189, 153, 228, 273, 429, 447, 15]
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
H = tr["hidden"].astype(np.float32)
Q = tr["q"]
qmax = Q.max(1)
g = np.argmax(Q, 1)
xb = tr["x_before"]
ea = E["e_ahead_dcol"]
base_ = (qmax >= 5) & (xb >= 200) & (xb < 330)
bins = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 22), (22, 27), (27, 35), (35, 50)]
for label, m0 in (("on ground", base_ & z["on_ground"]), ("airborne", base_ & z["airborne"])):
    print(f"\n### x 200-330, playing, {label}: rows " + " ".join(f"[{a},{b}):{int((m0 & (ea >= a) & (ea < b)).sum())}" for a, b in bins)
          + f" | no enemy ahead: {int((m0 & np.isnan(ea)).sum())}")
    print("unit | " + " ".join(f"[{a},{b})".rjust(7) for a, b in bins) + " |  none")
    for u in ul:
        vals = []
        for a, b in bins:
            m = m0 & (ea >= a) & (ea < b)
            vals.append(f"{H[m, u].mean():7.1f}" if m.sum() else "      -")
        print(f"{u:4d} | " + " ".join(vals) + f" | {H[m0 & np.isnan(ea), u].mean():5.1f}")
    print("greedy / a_held_prev per bin:")
    for a, b in bins:
        m = m0 & (ea >= a) & (ea < b)
        if m.sum() == 0:
            continue
        c = np.bincount(g[m], minlength=12) / m.sum()
        top = np.argsort(-c)[:3]
        print(f"  [{a},{b}): n {m.sum():3d} " + ", ".join(f"{NAMES[t]} {c[t]:.0%}" for t in top) +
              f" | A held prev {np.mean(z['a_held_prev'][m] == 1):.0%} | median qmax {np.median(qmax[m]):.1f}")
