"""Offline replay of a FEW hand-designed 9.weight edits on the recorded decisions of call 0 (no search, no fitting).
Q is linear in 9.weight given the recorded hidden activations, so new Q = recorded Q + hidden[:, h] * delta.
Reports, per situation, how many greedy decisions change and into what. This only shows the first decision that
would change; the game would then diverge, so it says nothing about scores.

Usage: python work/analysis/units/u15_replay.py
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
g0 = np.argmax(Q, 1)
xb = tr["x_before"]
st = qmax < 5
edge = z["at_left_edge"]
ea = np.nan_to_num(E["e_ahead_dcol"], nan=99)
pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(tr["episode"], tr["step"]))}
js = np.flatnonzero(z["jump_start"] & ~st)
early = np.array([pos.get((int(tr["episode"][i]), int(tr["step"][i]) + k), -1) for i in js for k in (1, 2, 3, 4)])
early = early[early >= 0]
early_m = np.zeros(len(Q), bool)
early_m[early] = True
early_m &= z["airborne"]
SIT = {
    "stuck pipe-2 top (edge)": st & (xb >= 600) & (xb <= 620) & edge,
    "stuck x625-700": st & (xb >= 625) & (xb <= 700),
    "stuck pipe-3 base": st & (xb >= 701) & (xb <= 736),
    "stuck pipe-4 base": st & (xb >= 860) & (xb <= 912),
    "playing ground": ~st & z["on_ground"],
    "playing early ascent (+1..+4)": ~st & early_m,
    "playing descending": ~st & z["descending"],
    "normal running (q>50 ground moving)": (qmax > 50) & z["on_ground"] & (np.nan_to_num(z["dx_prev"], nan=0) > 0),
    "playing enemy ahead <=20 cols": ~st & (ea <= 20),
    "playing ground & A held prev": ~st & z["on_ground"] & (z["a_held_prev"] == 1),
}
# (name, list of (action, unit, delta)) -- hand-designed, each motivated in the report
CANDS = [
    ("R1: 349 vetoes R+A+B less: W9[R+A+B,349] += 0.15", [(4, 349, 0.15)]),
    ("R2: 349 pushes R+A: W9[R+A,349] += 0.05", [(2, 349, 0.05)]),
    ("R3: 447 vetoes R+A+B less: W9[R+A+B,447] += 0.25", [(4, 447, 0.25)]),
    ("R4: 26 stops vetoing R+A+B: W9[R+A+B,26] += 0.56", [(4, 26, 0.56)]),
    ("R5: 349 pushes R+B: W9[R+B,349] += 0.10", [(3, 349, 0.10)]),
    ("R6: 153 (airborne near obstacles) pushes R+A+B: W9[R+A+B,153] += 0.3", [(4, 153, 0.3)]),
    ("R7: 122 pushes R+B (+0.15), 26 pushes R+A+B (+0.8)", [(3, 122, 0.15), (4, 26, 0.8)]),
    ("R8: 448 (ascent-selective) pushes R+A+B: W9[R+A+B,448] += 0.3", [(4, 448, 0.3)]),
    ("R9: bias only: 9.bias[R+A] += 0.3", [(2, "bias", 0.3)]),
]
SHOW = {"R7": [0, 7, 8, 11, 16, 27], "R6": [13]}
HOLDA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
for name, edits in CANDS:
    dQ = np.zeros_like(Q)
    for a, u, d in edits:
        dQ[:, a] += d if u == "bias" else H[:, u] * d
    g1 = np.argmax(Q + dQ, 1)
    ch = g1 != g0
    print(f"\n### {name}: changes {ch.mean():.1%} of all {len(Q)} greedy decisions")
    for k, m in SIT.items():
        if m.sum() == 0:
            continue
        c = ch & m
        trans = {}
        for i in np.flatnonzero(c):
            trans[(g0[i], g1[i])] = trans.get((g0[i], g1[i]), 0) + 1
        top = sorted(trans.items(), key=lambda kv: -kv[1])[:4]
        holdA0, holdA1 = HOLDA[g0[m]].mean(), HOLDA[g1[m]].mean()
        print(f"  {k:38s} n {m.sum():5d}: changed {c.sum() / m.sum():6.1%} | greedy holds A {holdA0:.0%} -> {holdA1:.0%} | "
              + ", ".join(f"{NAMES[a]}->{NAMES[b]} {n}" for (a, b), n in top))
    key = name.split(":")[0]
    for e in SHOW.get(key, []):
        rows = np.flatnonzero(tr["episode"] == e)[-12:]
        seq = " ".join(f"s{tr['step'][i]}:{NAMES[g0[i]]}{'->' + NAMES[g1[i]] if g1[i] != g0[i] else ''}" for i in rows)
        print(f"    ep {e} last 12 greedy decisions (old->new): {seq}")
