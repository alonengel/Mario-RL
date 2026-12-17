"""List every recorded decision whose greedy action changes under a candidate edit (with context).
Usage: python changes.py CALL CAND [--nonA-only]"""
import sys
import numpy as np
from common import load, base, obs_for, valid_rows, qh, HOLDS_A, SHORT, HERE
import candidates

call, name = int(sys.argv[1]), sys.argv[2]
nonA_only = "--nonA-only" in sys.argv
res, tr, z = load(call)
rows = valid_rows(tr)
c = np.load(HERE / f"replay_base_{call:03d}.npz")
Q0, H0 = c["Q"], c["H"]
w0 = base()
desc, make = candidates.CANDS[name]
w1 = make(base())
if candidates.needs_forward(w1, w0):
    Q1, H1 = qh(w1, obs_for(tr, rows))
else:
    Q1 = H0.astype(np.float64) @ w1["9.weight"].T.astype(np.float64) + w1["9.bias"].astype(np.float64)
g0, g1 = Q0.argmax(1), Q1.argmax(1)
ch = np.flatnonzero(g0 != g1)
if nonA_only:
    ch = ch[HOLDS_A[g0[ch]] != HOLDS_A[g1[ch]]]
print(f"{name}: {desc}\n{len(ch)} changed rows")
print(" ep  step    x rowB  dy G  prevact actual  | base -> new  (gap base, new margin) | a_run")
for p in ch:
    i = rows[p]
    gap0 = Q0[p][g0[p]] - Q0[p][g1[p]]
    m1 = Q1[p][g1[p]] - np.sort(Q1[p])[-2]
    pa = z["prev_action"][i]
    print(f" {tr['episode'][i]:2d} {tr['step'][i]:5d} {tr['x_before'][i]:4d} {z['mario_row_bottom'][i]:4d} {z['dy'][i]:4.0f} "
          f"{'G' if z['on_ground'][i] else '.'} {SHORT[pa] if pa >= 0 else '-':>5s} {SHORT[tr['action'][i]]:>4s}{'*' if tr['random'][i] else ' '} | "
          f"{SHORT[g0[p]]:>3s} -> {SHORT[g1[p]]:3s} ({gap0:.2f}, {m1:.2f}) | {z['a_run'][i]}")
