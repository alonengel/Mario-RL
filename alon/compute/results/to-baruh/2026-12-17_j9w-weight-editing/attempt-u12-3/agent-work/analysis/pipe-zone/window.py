"""What the net did in the x window where successful running jumps over pipe 3 (x 667-692) and pipe 4 (x 840-862)
started, on the FIRST pass through the window: action, A state (fresh/held/none), Mario on ground or in the air.
python work/analysis/pipe-zone/window.py"""
import numpy as np

from jumps import standing
from pz import HAS_A, HERE, SHORT, load_trace

t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
X, A, R, E, Q = t["x_before"], t["action"], t["random"], t["episode"], t["q"]
top = mp["top"]
GROUPS = {722: ({9, 10, 20, 21}, (664, 692)), 898: ({2, 9, 12, 26}, (815, 862))}
for xb, (succ, (lo, hi)) in GROUPS.items():
    print(f"\n=== pipe block {xb}: window x {lo}-{hi}, first pass (stop at first x > {hi}); successes (running clear) {sorted(succ)}")
    for e in range(30):
        rows = np.flatnonzero(E == e)
        ks = [k for k in range(1, len(rows)) if lo <= X[rows[k]] <= hi]
        if not ks:
            continue
        k0 = ks[0]
        seq = []
        k = k0
        while k < len(rows) and X[rows[k]] <= hi and k - k0 < 12:
            i = rows[k]
            a = int(A[i])
            st = standing(int(X[i]), top[i])
            s = "g" if st else ("?" if st is None else "a")
            astate = "^" if HAS_A[a] and not HAS_A[A[rows[k - 1]]] else ("=" if HAS_A[a] else "")
            seq.append(f"{X[i]}:{SHORT[a]}{'*' if R[i] else ''}{astate}[{s}]")
            k += 1
        tag = "SUCCESS" if e in succ else "fail/other"
        print(f"ep {e:2d} {tag:10s} " + " ".join(seq))
print("\nlegend: ^ fresh A press, = A held, [g] Mario standing, [a] airborne, [?] unknown")
