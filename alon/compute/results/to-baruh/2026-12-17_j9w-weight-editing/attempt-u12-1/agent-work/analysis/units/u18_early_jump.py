"""Why does the network start its jump too early at the first Goomba? Compare Q[R+A+B]-Q[R+B] unit contributions for
on-ground playing rows at x 200-330 with the Goomba 27-35 columns ahead (jumps) vs 35-50 columns ahead (runs).
Usage: python work/analysis/units/u18_early_jump.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

res, tr = load_call(0)
w = base()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
H = tr["hidden"].astype(np.float64)
Q = tr["q"].astype(np.float64)
qmax = Q.max(1)
xb = tr["x_before"]
ea = E["e_ahead_dcol"]
m0 = (qmax >= 5) & (xb >= 200) & (xb < 330) & z["on_ground"]
d = W9[4] - W9[3]
sets = {"27-35 cols": m0 & (ea >= 27) & (ea < 35), "35-50 cols": m0 & (ea >= 35) & (ea < 50),
        "15-27 cols": m0 & (ea >= 15) & (ea < 27), "no enemy ahead (x 200-330)": m0 & np.isnan(ea)}
C = {k: (H[m] * d[None, :]).mean(0) for k, m in sets.items()}
for k, m in sets.items():
    print(f"{k}: n {m.sum()}, mean Q[R+A+B]-Q[R+B] {np.mean(Q[m, 4] - Q[m, 3]):+.2f}, mean x {xb[m].mean():.0f}")
diff = C["27-35 cols"] - C["35-50 cols"]
print("largest differences in the contribution to Q[R+A+B]-Q[R+B] (27-35 minus 35-50 cols):")
for u in np.argsort(-np.abs(diff))[:12]:
    print(f"  unit {u:3d}: {diff[u]:+.2f} (27-35: {C['27-35 cols'][u]:+.2f}, 35-50: {C['35-50 cols'][u]:+.2f}; act {H[sets['27-35 cols'], u].mean():.1f} vs {H[sets['35-50 cols'], u].mean():.1f}; W9 diff {d[u]:+.3f})")
# rows list
for i in np.flatnonzero(sets["27-35 cols"] | sets["35-50 cols"]):
    print(f"  row {i} ep {tr['episode'][i]} step {tr['step'][i]} x {xb[i]} enemy {ea[i]:.1f} greedy {NAMES[int(np.argmax(Q[i]))]} "
          f"RAB-RB {Q[i, 4] - Q[i, 3]:+.2f} Aprev {z['a_held_prev'][i]}")
