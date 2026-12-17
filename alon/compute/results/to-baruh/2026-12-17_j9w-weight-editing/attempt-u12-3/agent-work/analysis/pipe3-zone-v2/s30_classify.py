"""Classify every changed row (x 560-920) of a take-off-hold candidate by its A-button consequence, using the recorded
history: GOOD = keeps A at press+1/press+2 of a fresh GROUND press (no cut); BAD-air = adds a press while airborne;
BAD-trap = keeps A held where the record released it after an AIR press or a long hold (that release is what allows the
next fresh ground press); press-G = adds a ground press; other = same A state. Lists GOOD and BAD rows with the
game's outcome in that call."""
import sys

import numpy as np

from evalc import _load, apply, qs
from p3c import HAS_A, HERE, SHORT, load_trace, weights

CANDS = {
    "P1 W9[4,322]+0.17": [("9.weight", (4, 322), 0.17)],
    "C1 W9[4,153]+0.10": [("9.weight", (4, 153), 0.10)],
    "C5 W9[4,153]+0.05 W9[4,189]+0.10": [("9.weight", (4, 153), 0.05), ("9.weight", (4, 189), 0.10)],
    "C4 W9[4,189]+0.20": [("9.weight", (4, 189), 0.20)],
}
w1 = weights(1)
for name in (sys.argv[1:] or list(CANDS)):
    wn = apply(CANDS[name], w1)
    print(f"\n=== {name}")
    for call in (0, 1):
        t, res = load_trace(call)
        P = np.load(HERE / f"lab_{call:03d}.npz")
        d = _load(call)
        q0, q1 = qs(call, w1), qs(call, wn)
        a0, a1 = q0.argmax(1), q1.argmax(1)
        cnt = {}
        lines = []
        for j in np.flatnonzero((a0 != a1) & (d["x"] >= 560) & (d["x"] <= 920)):
            e, p = d["ep"][j], d["pos"][j]
            r = np.flatnonzero(t["episode"] == e)
            act = t["action"][r]
            ph = d["ph"][j]
            if HAS_A[a1[j]] and not HAS_A[a0[j]]:
                if d["prevA"][j]:
                    k = p - 1
                    while k > 0 and HAS_A[act[k - 1]]:
                        k -= 1          # k = position of the press that started the current A run
                    ground_press = P["phase"][r[k]] == 0
                    kind = "GOOD" if (ground_press and p - k <= 2) else "BAD-trap"
                else:
                    kind = "press-G" if ph == 0 else "BAD-air"
            else:
                kind = "other"
            cnt[kind] = cnt.get(kind, 0) + 1
            if kind != "other":
                lines.append(f"     {kind:8s} e{e:2d} p{p:3d} x{d['x'][j]:4d} {'GUDA?'[ph]} {SHORT[a0[j]]}>{SHORT[a1[j]]} "
                             f"(game max_x {res['episodes'][e]['max_x']} {res['episodes'][e]['end']})")
        print(f"  call {call:03d}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
        print("\n".join(sorted(lines)))
