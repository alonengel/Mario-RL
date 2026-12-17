"""How much room do LOW/MID/HIGH rows leave for a per-unit boost of R+B (or R+A+B) carried by a given unit?
For unit u and target action a: per row, the boost per unit activation that would make a the argmax =
(Qmax - Q[a]) / h[u] (rows with h[u] > 0.5). Prints percentiles by regime and the fraction of rows that would flip at a
few reference sizes. Reference = call-001 network. python work/analysis/pit1/p12_room.py"""
import numpy as np

from pitcommon import NAMES
from pitcommon2 import H

for call in (1, 0):
    Hc = H(call)
    q = Hc["q"]
    qmax = q.max(1)
    reg = np.where(qmax <= 5, "LOW", np.where(qmax <= 50, "MID", "HIGH"))
    for u, a in ((432, 3), (322, 4), (382, 4), (37, 3)):
        hv = Hc["h"][:, u]
        need = (qmax - q[:, a]) / np.maximum(hv, 1e-9)
        print(f"call {call} unit {u} -> {NAMES[a]}:")
        for g in ("LOW", "MID", "HIGH"):
            m = (reg == g) & (hv > 0.5) & (q.argmax(1) != a)
            if m.sum() == 0:
                continue
            v = need[m]
            fl = {c: float(np.mean(v < c)) for c in (0.1, 0.2, 0.3, 0.5, 1.0)}
            print(f"   {g:4s} rows with h>0.5 and argmax != {NAMES[a]}: {m.sum():5d}  need p5/p25/p50: "
                  + " ".join(f"{p:.2f}" for p in np.percentile(v, [5, 25, 50]))
                  + "  | would flip at size " + " ".join(f"{c}:{fl[c] * 100:.0f}%" for c in fl))
