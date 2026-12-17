"""Flip thresholds (call 0, offline statistics, no edit is applied): for a unit h and an action a, a change delta of
W9[a, h] raises Q[a] by delta * hidden[h]; action a becomes greedy where delta > (Q[greedy] - Q[a]) / hidden[h].
For each (unit, action, situation) the percentiles 10/25/50/75/90 of that ratio over the situation's rows
(rows where the unit is inactive can never flip: reported as the share 'never'). Negative delta works the same way for
pushing the greedy action down (not shown).

Usage: python work/analysis/units/u19_flip_thresholds.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
H = tr["hidden"].astype(np.float64)
Q = tr["q"].astype(np.float64)
qmax = Q.max(1)
g = np.argmax(Q, 1)
xb = tr["x_before"]
st = qmax < 5
play = ~st
edge = z["at_left_edge"]
ea = np.nan_to_num(E["e_ahead_dcol"], nan=99)
pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(tr["episode"], tr["step"]))}
early = np.zeros(len(Q), bool)
for i in np.flatnonzero(z["jump_start"] & play):
    for k in (1, 2, 3, 4):
        j = pos.get((int(tr["episode"][i]), int(tr["step"][i]) + k), -1)
        if j >= 0 and z["airborne"][j]:
            early[j] = True
SIT = {
    "stuck pipe-2 top": st & (xb >= 600) & (xb <= 620) & edge,
    "stuck pipe-3 base": st & (xb >= 701) & (xb <= 736),
    "stuck pipe-4 base": st & (xb >= 860) & (xb <= 912),
    "playing early ascent": early,
    "playing ground": play & z["on_ground"],
    "normal running": (qmax > 50) & z["on_ground"] & (np.nan_to_num(z["dx_prev"], nan=0) > 0),
    "playing ground, A held, enemy<=25": play & z["on_ground"] & (z["a_held_prev"] == 1) & (ea <= 25),
}
CASES = [(349, 2), (349, 3), (349, 4), (322, 4), (367, 4), (148, 4), (447, 4), (153, 4), (448, 4), (15, 4), (429, 4),
         (122, 3), (26, 4), (129, 4)]
print("delta needed on W9[a, h] to make a greedy: percentiles 10/25/50/75/90 over rows of the situation "
      "('never' = unit inactive; rows where a is already greedy count as 0)")
for u, a in CASES:
    print(f"\nunit {u}, action {NAMES[a]}:")
    for k, m in SIT.items():
        rows = np.flatnonzero(m)
        if len(rows) == 0:
            continue
        gap = Q[rows].max(1) - Q[rows, a]
        act = H[rows, u]
        ok = act > 0.05
        ratio = np.where(ok, gap / np.maximum(act, 1e-9), np.inf)
        ratio[gap <= 0] = 0
        fin = ratio[np.isfinite(ratio)]
        if len(fin) == 0:
            print(f"   {k:36s} n {len(rows):5d}: never (unit inactive)")
            continue
        pc = np.percentile(ratio, [10, 25, 50, 75, 90])
        print(f"   {k:36s} n {len(rows):5d}: mean act {act.mean():6.2f} | never {np.mean(~ok & (gap > 0)):5.0%} | "
              + " ".join(f"{v:7.3f}" if np.isfinite(v) else "    inf" for v in pc))
