"""T1 detail: first-Goomba-zone rows (x 200-320) flipped by W9[4,153] += c, for c = 0.10 and 0.12."""
import numpy as np
import evalx as E
from syn_common import NAMES

for c in (0.10, 0.12):
    dw = np.zeros_like(E.W9b); dw[4, 153] = c
    A1 = E.new_q(dw).argmax(1)
    s = np.flatnonzero((A1 != E.A0) & (E.x >= 200) & (E.x <= 320))
    print(f"c={c}: first-Goomba-zone flips:", "; ".join(
        f"e{E.ep[i]} x{E.x[i]} ph{'GUDA?'[E.ph[i]]} {NAMES[E.A0[i]]}>{NAMES[A1[i]]} h153 {E.H[i,153]:.1f}" for i in s))
