"""Per-decision timeline of the candidate detector features for chosen episode ranges (statistics/inspection only).
usage: python s15_timeline.py EP:FROM:TO [...]"""
import sys
import numpy as np
from ld_common import load, positions, NAMES, HAS_A


def fidx(s):
    c = int(s[1:s.index("(")])
    r, k = map(int, s[s.index("(") + 1:s.index(")")].split(","))
    return c * 49 + r * 7 + k


d = load(hidden=False)
P = positions(d)
F = d["F"]
sc = P["SC"]
cols = {"c24(4,2)": ["c24(4,2)"], "c63(4,2)": ["c63(4,2)"],
        "D1": ["c54(3,2)", "c15(3,2)", "c15(2,2)", "c54(2,2)", "c26(2,3)"]}
vals = {}
for k, specs in cols.items():
    v = np.zeros(len(d["R"]))
    for s in specs:
        x = F[:, fidx(s)].astype(np.float64)
        v += x / x[sc].std()
    vals[k] = v
for spec in sys.argv[1:]:
    e, a, b = map(int, spec.split(":"))
    ii = np.flatnonzero((d["ep"] == e) & (d["pos"] >= a) & (d["pos"] <= b))
    print(f"\n== ep {e} pos {a}-{b}")
    print("  pos    x   m  ph  feet  action  Qmax | " + " ".join(f"{k:>9s}" for k in cols))
    for i in ii:
        ph = "L" if d["land"][i] else ("F" if d["fg"][i] else "GUDA?"[d["ph"][i]])
        print(f"  {d['pos'][i]:3d} {d['x'][i]:4d} {d['m'][i]:3d}  {ph}{d['uk'][i] if d['ph'][i] == 1 else d['gk'][i]:<2d} {d['feet'][i]:4.0f}  "
              f"{NAMES[d['act'][i]]:6s}{'*' if d['rnd'][i] else ' '} {d['qmax'][i]:6.1f} | " +
              " ".join(f"{vals[k][i]:9.2f}" for k in cols))
