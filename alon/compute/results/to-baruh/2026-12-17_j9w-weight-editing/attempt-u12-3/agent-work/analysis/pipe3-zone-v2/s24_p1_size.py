"""Size sensitivity of P1 (W9[4,322] += d) for three hand-picked sizes: margins at the three target cut rows and the
number of changed rows by regime / A-consequence. Rows that change only at the larger size are listed."""
import numpy as np

from evalc import _load, apply, qs
from p3c import HAS_A, SHORT, weights

w1 = weights(1)
prev = {0: None, 1: None}
for dsz in (0.15, 0.17, 0.20):
    wn = apply([("9.weight", (4, 322), dsz)], w1)
    line = []
    for call in (0, 1):
        d = _load(call)
        q0, q1 = qs(call, w1), qs(call, wn)
        a0, a1 = q0.argmax(1), q1.argmax(1)
        qm = q0.max(1)
        ch = a0 != a1
        reg = np.where(qm <= 5, 0, np.where(qm <= 50, 1, 2))
        pa = d["prevA"]
        press = ch & ~pa & ~HAS_A[a0] & HAS_A[a1]
        relm = ch & pa & ~HAS_A[a0] & HAS_A[a1]
        line.append(f"call {call:03d}: changed {ch.sum()} (L {ch[reg == 0].sum()} M {ch[reg == 1].sum()} H {ch[reg == 2].sum()}), "
                    f"press+ {press.sum()} (air {(press & (d['ph'] != 0)).sum()}), release- {relm.sum()} (D {(relm & (d['ph'] == 2)).sum()})")
        if prev[call] is not None:
            new = np.flatnonzero(ch & ~prev[call])
            line.append(f"    new at {dsz}: " + "; ".join(f"e{d['ep'][j]}p{d['pos'][j]}x{d['x'][j]}{'GUDA?'[d['ph'][j]]}{int(pa[j])}:{SHORT[a0[j]]}>{SHORT[a1[j]]}(Q{qm[j]:.0f})" for j in new))
        prev[call] = ch
        if call == 1:
            m = []
            for e, p in ((1, 61), (13, 58), (23, 70)):
                j = np.flatnonzero((d["ep"] == e) & (d["pos"] == p))[0]
                s = np.sort(q1[j])
                m.append(f"e{e}:{SHORT[a1[j]]}{s[-1] - s[-2]:+.2f}")
            line.append("    target rows (call 001): " + " ".join(m))
    print(f"--- d = {dsz}")
    print("\n".join(line))
