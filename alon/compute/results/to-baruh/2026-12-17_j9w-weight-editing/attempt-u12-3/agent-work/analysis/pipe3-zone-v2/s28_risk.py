"""Risk check for take-off-hold candidates: rows where the edit ADDS an A press while Mario is airborne (press+ in
U/D/other) or KEEPS A held while descending (release- in D), in calls 000 and 001, x 560-920, with the game's outcome.
These are the rows that can create a new A-held landing (no jump possible at the landing)."""
import sys

import numpy as np

from evalc import _load, apply, qs
from p3c import HAS_A, SHORT, load_trace, weights

CANDS = {
    "P1 W9[4,322]+0.17": [("9.weight", (4, 322), 0.17)],
    "C1 W9[4,153]+0.10": [("9.weight", (4, 153), 0.10)],
}
w1 = weights(1)
for name in (sys.argv[1:] or list(CANDS)):
    wn = apply(CANDS[name], w1)
    print(f"\n=== {name}")
    for call in (0, 1):
        _, res = load_trace(call)
        d = _load(call)
        q0, q1 = qs(call, w1), qs(call, wn)
        a0, a1 = q0.argmax(1), q1.argmax(1)
        ch = a0 != a1
        pa = d["prevA"]
        ph = d["ph"]
        bad = ch & ((~pa & ~HAS_A[a0] & HAS_A[a1] & (ph != 0)) | (pa & ~HAS_A[a0] & HAS_A[a1] & (ph == 2)))
        good = ch & pa & ~HAS_A[a0] & HAS_A[a1] & ((ph == 0) | (ph == 1))
        zone = (d["x"] >= 560) & (d["x"] <= 920)
        for lab, m in (("risky (air press added / A kept while descending)", bad), ("hold kept at G/U (cut removed)", good)):
            js = np.flatnonzero(m & zone)
            print(f"  call {call:03d} {lab}: {len(js)} in the zone, {int(m.sum())} overall")
            for j in js:
                e = d["ep"][j]
                print(f"     e{e:2d} p{d['pos'][j]:3d} x{d['x'][j]:4d} {'GUDA?'[ph[j]]} prevA {int(pa[j])} {SHORT[a0[j]]}>{SHORT[a1[j]]} "
                      f"gap {q0[j, a0[j]] - q0[j, a1[j]]:.2f}  (game max_x {res['episodes'][e]['max_x']})")
