"""Call 3 (try3a = try2 with Left biases -5): what try2 would have chosen in call 3's own gap-2-3 flights.
try2's Q on a call-3 observation is exactly q_recorded + 5 for the four Left actions (only 9.bias differs).
For every game: the rows from x >= 500 to the first gap landing / death, with the recorded action, the try2 greedy,
the try2 lead of the best Left action over the best non-Left action, and the Goomba relative position.
Usage: python work/analysis/gap23/g08_c3_counterfactual.py [EP ...]"""
import sys
import numpy as np
from g23lib import load, HERE, SHORT, HOLDS_L, vstate

res, tr, z = load(3)
g = dict(np.load(HERE / "goomba_003.npz"))
q3 = tr["q"].astype(np.float64)
q2 = q3.copy()
q2[:, HOLDS_L] += 5.0
g2 = q2.argmax(1)
lead = q2[:, HOLDS_L].max(1) - q2[:, ~HOLDS_L].max(1)
eps = [int(a) for a in sys.argv[1:]] or range(30)
ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
summary = []
for e in eps:
    m = np.flatnonzero(ep == e)
    sel = m[(xb[m] >= 500) & (xb[m] <= 735)]
    if len(sel) == 0:
        continue
    print(f"=== c3 ep {e} max {res['episodes'][e]['max_x']}")
    nl = []
    for i in range(sel[0], sel[-1] + 1):
        gl = g["lx"][i]
        grel = f"G{gl - xb[i]:+.0f}" if np.isfinite(gl) else ""
        mark = "  <== try2 LEFT" if HOLDS_L[g2[i]] and not tr["random"][i] else ""
        if mark and z["airborne"][i]:
            nl.append(f"{SHORT[g2[i]]}@{xb[i]}/ft{z['mario_row_bottom'][i]}")
        print(f"  s{st[i]:4d} x{xb[i]:4d} ft{z['mario_row_bottom'][i]:3d}{vstate(z, i)} act {SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '}"
              f" try2 {SHORT[g2[i]]:3s} leftlead {lead[i]:+6.2f} {grel}{mark}")
    summary.append(f"ep {e}: try2 would steer left in the air at " + (" ".join(nl) if nl else "-"))
print("\n".join(summary))
