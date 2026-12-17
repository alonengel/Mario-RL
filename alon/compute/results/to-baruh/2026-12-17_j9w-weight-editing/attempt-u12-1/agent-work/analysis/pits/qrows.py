"""Print the full step-1 Q vector (exact, from the cache) of chosen decisions, sorted, with the gap of every
action to the greedy one. Usage: python qrows.py CALL:EP:STEP [...]"""
import sys
import numpy as np
from pitlib import load, SHORT, HERE

data, cache = {}, {}
for spec in sys.argv[1:]:
    c, e, s = (int(t) for t in spec.split(":"))
    if c not in data:
        data[c] = load(c)
        cache[c] = dict(np.load(HERE / f"cache_{c:03d}.npz"))
    res, tr, z = data[c]
    i = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s))[0]
    rows = cache[c]["rows"]
    p = np.searchsorted(rows, i)
    q = cache[c]["Q"][p] if (p < len(rows) and rows[p] == i) else tr["q"][i]
    o = np.argsort(-q)
    print(f"c{c} ep{e} s{s} x {tr['x_before'][i]} feet {z['mario_row_bottom'][i]} act {SHORT[tr['action'][i]]}"
          f"{'*' if tr['random'][i] else ''}: " + " ".join(f"{SHORT[a]}{q[a]-q[o[0]]:+.2f}" for a in o))
