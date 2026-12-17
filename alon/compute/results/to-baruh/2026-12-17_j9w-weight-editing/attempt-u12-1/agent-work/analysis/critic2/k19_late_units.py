"""Late level (x >= 1560) in call 4: every decision decided by any edited unit of steps 1-3 (C1 u0, T1 u7, T2 u1,
T3 u2, T4 u10, E1 = 0.2 x h367 on R+A, E122, E4 u4), with state, the action without the unit, and the game outcome.
Usage: python work/analysis/critic2/k19_late_units.py [XMIN]"""
import sys

import numpy as np

from k00_lib import load, nets, SH, state_str

xmin = int(sys.argv[1]) if len(sys.argv) > 1 else 1560
W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
d = load(4)
h = np.maximum(d["pre3"].astype(np.float64), 0)
q = d["Q_try3"].astype(np.float64)
g = q.argmax(1)
terms = {}
for name, u in (("C1", 0), ("T1", 7), ("T2", 1), ("T3", 2), ("T4", 10), ("E4", 4)):
    terms[name] = h[:, [u]] * W3[:, u][None, :]
t = np.zeros_like(q)
t[:, 2] = 0.20 * h[:, 367]
terms["E1"] = t
t = np.zeros_like(q)
t[:, 5] = 0.6 * h[:, 122]
terms["E122"] = t
sel = np.flatnonzero((d["x_before"] >= xmin) & ~d["random"])
for i in sel:
    who = [(k, (q[i] - tt[i]).argmax()) for k, tt in terms.items() if (q[i] - tt[i]).argmax() != g[i]]
    if who:
        print(f"e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:5d} {state_str(d, i):4s} ft{d['mario_row_bottom'][i]:3d} "
              f"Ap{d['a_held_prev'][i]:2d} try3 {SH[g[i]]:>3s} | " +
              ", ".join(f"{k}: without it {SH[a]}" for k, a in who) +
              f" | game max x {d['ep_max'][i]}, {d['ep_len'][i] - d['step'][i]} decisions before the end")
