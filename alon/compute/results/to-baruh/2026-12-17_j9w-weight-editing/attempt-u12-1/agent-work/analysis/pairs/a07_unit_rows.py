"""Per-row pre-activations of chosen units along every post-pit-2 arrival (calls 0-3), with x, ground flag, A held in the
previous decision, first/second Goomba centre distance, action and recorded a_pref.
Usage: python work/analysis/pairs/a07_unit_rows.py U1,U2,... [XLO XHI]"""
import sys
import numpy as np
from pairrows import pair_rows, ARR
from pairlib import short, a_pref

units = [int(u) for u in sys.argv[1].split(",")]
xlo = int(sys.argv[2]) if len(sys.argv) > 2 else 1424
xhi = int(sys.argv[3]) if len(sys.argv) > 3 else 1560
for call in range(4):
    p = pair_rows(call, zone_only=True)
    for e in ARR[call]:
        m = np.flatnonzero((p["ep"] == e) & (p["x"] >= xlo) & (p["x"] <= xhi))
        print(f"--- call {call} ep {e}")
        print("  step     x  g Ah   dc1   dc2 act   aP(s2) | " + " ".join(f"{u:6d}" for u in units))
        for k in m:
            print(f"  s{p['step'][k]:4d} {p['x'][k]:5d} {'G' if p['gnd'][k] else '.'} {int(p['aheld'][k]):+d} "
                  f"{p['dc1'][k]:5.0f} {p['dc2'][k]:5.0f} {short(p['action'][k]):3s}{'*' if p['random'][k] else ' '} "
                  f"{a_pref(p['q'][k]):+6.2f} | " + " ".join(f"{p['pre'][k, u]:6.1f}" for u in units))
