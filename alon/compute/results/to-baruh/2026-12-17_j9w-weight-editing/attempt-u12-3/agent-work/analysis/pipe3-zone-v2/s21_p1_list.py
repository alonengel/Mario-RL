"""Every row changed by P1 (W9[4,322] += 0.17 on top of try1), calls 000 and 001: x, phase, recorded A state before,
try1 choice -> P1 choice, regime, A consequence. Summary by x band and kind."""
import numpy as np

from evalc import _load, apply, qs
from p3c import HAS_A, SHORT, weights

w1 = weights(1)
wn = apply([("9.weight", (4, 322), 0.17)], w1)
for call in (0, 1):
    d = _load(call)
    q0, q1 = qs(call, w1), qs(call, wn)
    a0, a1 = q0.argmax(1), q1.argmax(1)
    qm = q0.max(1)
    ch = np.flatnonzero(a0 != a1)
    bands = [(0, 400), (400, 560), (560, 640), (640, 760), (760, 920), (920, 4000)]
    print(f"\n=== call {call:03d}: {len(ch)} changed rows")
    for lo, hi in bands:
        s = [j for j in ch if lo <= d["x"][j] < hi]
        if not s:
            continue
        kinds = {}
        for j in s:
            pa = d["prevA"][j]
            k = ("press+" if not pa else "release-") if (HAS_A[a1[j]] and not HAS_A[a0[j]]) else "same-A"
            reg = "L" if qm[j] <= 5 else ("M" if qm[j] <= 50 else "H")
            key = f"{k}/{'GUDA?'[d['ph'][j]]}/{reg}"
            kinds[key] = kinds.get(key, 0) + 1
        print(f"  x {lo}-{hi}: {len(s)} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))
        if lo >= 400 and len(s) <= 40:
            print("     " + "; ".join(f"e{d['ep'][j]}p{d['pos'][j]}x{d['x'][j]}{'GUDA?'[d['ph'][j]]}{int(d['prevA'][j])}:{SHORT[a0[j]]}>{SHORT[a1[j]]}" for j in s))
