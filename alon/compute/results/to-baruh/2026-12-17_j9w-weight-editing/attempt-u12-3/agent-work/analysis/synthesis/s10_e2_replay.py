"""E2 (W9[4,122] -= 0.18) on the first-Goomba death episodes: baseline vs edited argmax per decision.
The edited choice is exact on the recorded input only until the first decision whose physical effect differs
(a real take-off, or a different direction/noop), as argued in the first-goomba report."""
import numpy as np
import evalx as E
from syn_common import NAMES, HAS_A

dw = np.zeros_like(E.W9b); dw[4, 122] = -0.18
Q2 = E.new_q(dw)
A2 = Q2.argmax(1)
rr = E.ROWS
for e, a, b in ((0, 17, 26), (7, 24, 30), (8, 18, 24), (11, 22, 29), (16, 21, 28), (27, 14, 20), (29, 15, 22)):
    print(f"--- ep {e}")
    rows_e = np.flatnonzero(E.D["ep"] == e)
    for p in range(a, b + 1):
        r = rows_e[p] if p < len(rows_e) else None
        if r is None:
            break
        i = np.searchsorted(rr, r)
        if i >= len(rr) or rr[i] != r:
            continue
        rec = E.D["act"][r]
        print(f"  p{p:3d} x{E.D['x'][r]:4d} ph{'GUDA?'[E.D['phase'][r]]} rec {NAMES[rec]:6s}{'*' if E.D['rnd'][r] else ' '} base-argmax {NAMES[E.A0[i]]:6s} "
              f"E2 {NAMES[A2[i]]:6s} h122 {E.H[i,122]:5.1f} base RAB-2nd {np.sort(E.Q0[i])[-1]-np.sort(E.Q0[i])[-2] if E.A0[i]==4 else 0:5.2f}")
