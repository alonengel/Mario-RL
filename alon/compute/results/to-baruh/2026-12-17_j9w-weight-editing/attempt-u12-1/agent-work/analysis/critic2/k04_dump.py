"""Per-decision dump of games of a call, with the step-3 edits' activity.
Columns: step, x, dx (to the next decision), feet row, state (gnd/asc/desc/apex/?), A held in the previous decision,
recorded action (* = random), try3 greedy, try2 greedy on the same observation, a_pref of try3, h122, h10, h4, pre230,
which step-3 edits decide this row (removing the edit alone from try3 changes the greedy action), qmax.
Usage: python work/analysis/critic2/k04_dump.py CALL EP[,EP...] [FROM_STEP TO_STEP]"""
import sys

import numpy as np

from k00_lib import load, nets, SH, HA, apref, state_str, ZNAMES

call, eps = int(sys.argv[1]), [int(e) for e in sys.argv[2].split(",")]
lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10**6)
W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
d = load(call)
h = np.maximum(d["pre3"].astype(np.float64), 0)
q3 = d["Q_try3"].astype(np.float64)
q2 = d["Q_try2"].astype(np.float64)
g3, g2 = q3.argmax(1), q2.argmax(1)
ap3 = apref(q3)
terms = {"E122": np.zeros_like(q3), "E10": np.zeros_like(q3), "E4": h[:, [4]] * W3[:, 4][None, :]}
terms["E122"][:, 5] = 0.6 * h[:, 122]
terms["E10"][:, 3] = 8.0 * h[:, 10]
dec = {k: (q3 - t).argmax(1) != g3 for k, t in terms.items()}
for ep in eps:
    res = d["res"]["episodes"][ep]
    print(f"\ncall {call} ep {ep}: max x {res['max_x']}, length {res['length']}, end {res['end']}, "
          f"start steps {res['start_steps']}")
    m = np.flatnonzero((d["episode"] == ep) & (d["step"] >= lo) & (d["step"] <= hi))
    for i in m:
        dx = d["dx"][i]
        who = ",".join(k for k in dec if dec[k][i])
        print(f"s{d['step'][i]:3d} x{d['x_before'][i]:5d} dx{dx:5.1f} {ZNAMES[d['zone'][i]]:7s} "
              f"ft{d['mario_row_bottom'][i]:3d} {state_str(d, i):4s} Ap{d['a_held_prev'][i]:2d} "
              f"rec {SH[d['action'][i]]:>3s}{'*' if d['random'][i] else ' '} g3 {SH[g3[i]]:>3s} g2 {SH[g2[i]]:>3s} "
              f"aP3 {ap3[i]:+6.2f} h122 {h[i,122]:5.1f} h10 {h[i,10]:4.1f} h4 {h[i,4]:4.1f} "
              f"p230 {d['pre3'][i,230]:5.1f} qmax {q3[i].max():6.1f} {('<- ' + who) if who else ''}")
