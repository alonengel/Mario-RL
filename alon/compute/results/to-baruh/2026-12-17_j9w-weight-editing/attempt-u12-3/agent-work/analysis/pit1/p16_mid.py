"""MID/LOW-regime changes of candidates A and D on call 000 rows (jump-phase labels available), by phase, x zone and
A consequence; plus the exact current values of the proposed entries (call-001 weights)."""
import numpy as np

from evalpit import HC, PH0, PHN, a_cons, apply, D, W9_REF, B9_REF
from pitcommon import NAMES, SHORT

print("current call-001 values: W9[4,382] %.4f  W9[7,432] %.4f  W9[3,432] %.4f" % (W9_REF[4, 382], W9_REF[7, 432], W9_REF[3, 432]))
for name, edit in (("A", {"w9": [(3, 432, 0.20)]}), ("D", {"w9": [(4, 382, 1.00), (7, 432, -0.15)]})):
    W9, b9 = apply(edit)
    for call in (0, 1):
        Hc = HC[call]
        d = D(call)
        q_ref = Hc["h"] @ W9_REF.T + B9_REF
        q_new = Hc["h"] @ W9.T + b9
        ar, an = q_ref.argmax(1), q_new.argmax(1)
        qm = q_ref.max(1)
        tab = {}
        for j in np.flatnonzero((ar != an) & (qm <= 50)):
            r = Hc["rows"][j]
            x = d["x"][r]
            zone = "x<400" if x < 400 else ("pipe1-2 400-650" if x < 650 else ("pipe3 650-800" if x < 800 else ("pipe4 800-950" if x < 950 else ">950")))
            ph = PHN[int(PH0[r])] if call == 0 else "-"
            reg = "LOW" if qm[j] <= 5 else "MID"
            k = f"{reg} {zone:16s} ph {ph} {SHORT[NAMES[ar[j]]]}->{SHORT[NAMES[an[j]]]} [{a_cons(bool(d['prevA'][r]), ar[j], an[j])}]"
            tab[k] = tab.get(k, 0) + 1
        print(f"\n{name} call {call}: MID/LOW changed rows by zone / phase / transition")
        for k, v in sorted(tab.items()):
            print(f"   {v:4d}  {k}")
