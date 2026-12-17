"""Oracle (not buildable): what would a perfect 'no greedy left at x >= X0' change? Uses the step-2 Q on every
recorded observation of calls 0-3; a decision changes when the step-2 greedy action is a left action (non-random row).
Prints counts by zone, A-hold -> release share, the first changed decision per game, and the replacement actions.
Usage: python work/analysis/lateleft/ll25_oracle.py [X0=950]"""
import sys
import numpy as np
from lllib import load, LEFT, NONLEFT, NAMES, HOLDS_A, zone_of, ZNAMES, ZONES

X0 = float(sys.argv[1]) if len(sys.argv) > 1 else 950
for call in (0, 1, 2, 3):
    d = load(call)
    tr, rows, q2, z = d["tr"], d["rows"], d["q2"], d["z"]
    x = tr["x_before"][rows]
    g = q2.argmax(1)
    repl = np.array(NONLEFT)[q2[:, NONLEFT].argmax(1)]
    ch = np.isin(g, LEFT) & ~tr["random"][rows] & (x >= X0)
    zz = zone_of(x)
    print(f"\n=== call {call}: oracle no-left at x >= {X0}: {int(ch.sum())} decisions change; "
          f"A-hold -> release {int((ch & HOLDS_A[g] & ~HOLDS_A[repl]).sum())}")
    print("  by zone: " + ", ".join(f"{zn} {int((ch & (zz == i)).sum())}" for i, (zn, _, _) in enumerate(ZONES)
                                     if (ch & (zz == i)).any()))
    firsts = []
    for e in range(30):
        m = np.flatnonzero(ch & (tr["episode"][rows] == e))
        if len(m):
            p = m[0]
            i = rows[p]
            gs = "G" if z["on_ground"][i] else ("A" if z["airborne"][i] else "?")
            firsts.append(f"e{e}:s{int(tr['step'][i])}/x{int(x[p])}/{ZNAMES[zz[p]]}/{gs}/{NAMES[g[p]]}->{NAMES[repl[p]]}"
                          f" (game max {d['res']['episodes'][e]['max_x']})")
    print(f"  first changed decision per game ({len(firsts)} games):")
    for f in firsts:
        print("    " + f)
