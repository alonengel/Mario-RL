"""Split Q[a] - Q[b] of chosen decisions into hidden-unit contributions h_u * (W9[a,u] - W9[b,u]) (step-1 network
weights, recorded hidden activations; unit 0 is C1 in call 1 and 0 in call 0, so its contribution is recomputed).
Usage: python decomp.py A B CALL:EP:STEP [CALL:EP:STEP ...]   (A, B = action names like RAB RB)
Prints the top contributors per row and the per-unit mean over all given rows."""
import sys
import numpy as np
from pitlib import load, SHORT, load_weights, TRY1

a = SHORT.index(sys.argv[1])
b = SHORT.index(sys.argv[2])
w = load_weights(TRY1)
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
dw = W9[a] - W9[b]
cache = {}
allc = []
for spec in sys.argv[3:]:
    c, e, s = (int(t) for t in spec.split(":"))
    if c not in cache:
        cache[c] = load(c)
    res, tr, z = cache[c]
    i = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0]
    h = tr["hidden"][i].astype(np.float64)
    if c == 0:
        h[0] = 0.0
    contrib = h * dw
    tot = contrib.sum() + b9[a] - b9[b]
    allc.append(contrib)
    o = np.argsort(contrib)
    print(f"c{c} ep{e} s{s} x {tr['x_before'][i]} feet {z['mario_row_bottom'][i]} act {SHORT[tr['action'][i]]}"
          f"{'*' if tr['random'][i] else ''}  Q[{SHORT[a]}]-Q[{SHORT[b]}] = {tot:+.2f} (recorded {tr['q'][i][a]-tr['q'][i][b]:+.2f})")
    print("   for: " + " ".join(f"{u}:{contrib[u]:+.1f}(h{h[u]:.0f})" for u in o[::-1][:8]))
    print("   against: " + " ".join(f"{u}:{contrib[u]:+.1f}(h{h[u]:.0f})" for u in o[:8]))
m = np.mean(allc, 0)
o = np.argsort(m)
print("\nmean over rows: for " + " ".join(f"{u}:{m[u]:+.2f}" for u in o[::-1][:10]))
print("                against " + " ".join(f"{u}:{m[u]:+.2f}" for u in o[:10]))
