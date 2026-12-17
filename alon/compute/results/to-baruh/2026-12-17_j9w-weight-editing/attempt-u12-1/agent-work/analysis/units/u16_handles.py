"""Handle table (call 0, offline): for each behaviour, which active units are most selective for the TARGET decisions
relative to the PROTECTED decisions (where an edit should not act), and how they currently push the relevant
action pair. Selectivity = mean activation in target / mean activation in protected (+0.5 to avoid division by ~0),
plus the share of the unit's total activation mass that falls in the target set.

Usage: python work/analysis/units/u16_handles.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

res, tr = load_call(0)
w = base()
W9 = w["9.weight"].astype(np.float64)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
G = np.load(HERE / "unit_groups.npz")
units = G["trained"]
H = tr["hidden"].astype(np.float64)
Q = tr["q"].astype(np.float64)
qmax = Q.max(1)
st = qmax < 5
play = ~st
xb = tr["x_before"]
ea = np.nan_to_num(E["e_ahead_dcol"], nan=99)
ed = np.nan_to_num(np.abs(E["e_dcol"]), nan=99)
pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(tr["episode"], tr["step"]))}


def after(mask, ks):
    out = np.zeros(len(Q), bool)
    for i in np.flatnonzero(mask):
        for k in ks:
            j = pos.get((int(tr["episode"][i]), int(tr["step"][i]) + k), -1)
            if j >= 0:
                out[j] = True
    return out


early = after(z["jump_start"] & play, (1, 2, 3, 4)) & z["airborne"] & play
landed_A = play & z["on_ground"] & (z["a_held_prev"] == 1)
landed_A_all = z["on_ground"] & (z["a_held_prev"] == 1) & (z["landing"] | after(z["landing"], (1,)))
B = {
    "hold A during an ascent (playing, offsets +1..+4 after a jump start)": dict(
        target=early, protected=play & (z["on_ground"] | z["descending"]), pair=(4, 3)),
    "release A right after landing (on ground, A held in the previous decision, landing or the next row)": dict(
        target=landed_A_all, protected=(play & z["can_jump"]) | early, pair=(3, 4)),
    "release A right after landing, PLAYING only": dict(
        target=landed_A_all & play, protected=(play & z["can_jump"]) | early, pair=(3, 4)),
    "release A on the ground when A was held, PLAYING, enemy within 25 cols (Goomba deaths)": dict(
        target=landed_A & (ea <= 25), protected=(play & z["can_jump"]) | early, pair=(3, 4)),
    "escape a stuck state by going right (stuck rows)": dict(
        target=st, protected=play, pair=(2, 9)),
    "jump over an approaching Goomba (playing, on ground, A released, enemy 4-16 cols ahead)": dict(
        target=play & z["can_jump"] & (ea >= 4) & (ea <= 16), protected=play & z["on_ground"] & (ed > 25), pair=(4, 3)),
}
for name, d in B.items():
    t, p = d["target"], d["protected"]
    a, b = d["pair"]
    mt = H[t][:, units].mean(0)
    mp = H[p][:, units].mean(0)
    sel = (mt + 0.5) / (mp + 0.5)
    share = H[t][:, units].sum(0) / np.maximum(H[:, units].sum(0), 1e-9)
    dc = W9[a, units] - W9[b, units]
    print(f"\n### {name}\n    target rows {int(t.sum())}, protected rows {int(p.sum())}; pair Q[{NAMES[a]}] - Q[{NAMES[b]}]: "
          f"target median {np.median(Q[t, a] - Q[t, b]):+.2f}, protected median {np.median(Q[p, a] - Q[p, b]):+.2f}")
    print("    unit | mean act target | protected | selectivity | share of all activation in target | "
          f"W9[{NAMES[a]}]-W9[{NAMES[b]}] | current mean push in target")
    order = np.argsort(-sel)
    shown = 0
    for k in order:
        if mt[k] < 1.0:
            continue
        print(f"    {units[k]:4d} | {mt[k]:15.2f} | {mp[k]:9.2f} | {sel[k]:11.2f} | {share[k]:33.1%} | {dc[k]:+21.3f} | {mt[k] * dc[k]:+.2f}")
        shown += 1
        if shown >= 10:
            break
