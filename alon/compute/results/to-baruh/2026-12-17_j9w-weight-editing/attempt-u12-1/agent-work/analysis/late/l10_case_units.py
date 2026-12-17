"""Key unit activations (try1, exact) along the jump after pit 1 for the 11 arrivals at the mid-block group,
k = 0..5 decisions after the take-off. Usage: python work/analysis/late/l10_case_units.py [U,U,...]"""
import sys
import numpy as np
from latelib import load, short, HERE

UNITS = [int(u) for u in sys.argv[1].split(",")] if len(sys.argv) > 1 else [421, 399, 429, 15, 153, 0, 447, 181, 93, 273, 189]
CASES = [(1, 9, 130, "D"), (1, 10, 224, "D"), (1, 13, 124, "D"), (0, 9, 133, "D"), (0, 12, 267, "D"),
         (1, 3, 199, "P"), (1, 5, 295, "P"), (1, 24, 299, "P"), (1, 6, 183, "P"), (1, 26, 191, "P"), (0, 2, 352, "P")]
data = {}
for c in (0, 1):
    res, tr, z = load(c)
    cc = dict(np.load(HERE / f"cache_{c:03d}.npz"))
    pos = {r: j for j, r in enumerate(cc["rows"])}
    data[c] = (tr, z, cc, pos)
print("case     k  x    act   ft  aP     | " + " ".join(f"u{u:<4d}" for u in UNITS))
for call, e, s0, oc in CASES:
    tr, z, cc, pos = data[call]
    for k in range(6):
        m = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s0 + k))
        if not len(m):
            continue
        i = int(m[0])
        h = cc["h"][pos[i]] if i in pos else np.full(512, np.nan)
        print(f"{oc} c{call}e{e:<2d} k{k} {tr['x_before'][i]:5d} {short(tr['action'][i]):4s}{'*' if tr['random'][i] else ' '} "
              f"{z['mario_row_bottom'][i]:3d} {z['a_pref'][i]:+6.2f} | " + " ".join(f"{h[u]:5.1f}" for u in UNITS))
    print()
