"""Per-game decision tables for the target games of call 001 (last N decisions).
Columns: pos, x, dx (x change to the next row), action (* random), H = A held by the previous action, phase from the
locator (G/U/D/A/?), feet row, Qmax, Q of R+A+B / R+B / R+A / R / noop / L+A+B relative to the max, best A-action minus
best non-A action (A-adv), and the u122/u367/u349 activations (exact hidden)."""
import sys

import numpy as np

from lz_common import HERE, HAS_A, SHORT, TARGETS, exact_hidden, load_trace, ep_rows

N = int(sys.argv[1]) if len(sys.argv) > 1 else 18
t, res = load_trace(1)
rows, h, q = exact_hidden(1)
pos_of = {r: j for j, r in enumerate(rows)}
loc = np.load(HERE / "loc_001.npz")
PH = "GUDA?"
for zone, eps in TARGETS.items():
    for e in eps:
        rr = ep_rows(t, e)
        er = res["episodes"][e]
        print(f"\n=== {zone} ep {e}: {len(rr)} decisions, max_x {er['max_x']} ({er['end']})")
        print(" pos    x  dx  act   H ph  y   Qmax |  RAB    RB    RA     R  noop   LAB | A-adv |  u122  u367  u349")
        for p in range(max(0, len(rr) - N), len(rr)):
            r = rr[p]
            qq = t["q"][r].astype(float)
            qc = qq - qq.max()
            dx = (t["x_before"][rr[p + 1]] - t["x_before"][r]) if p + 1 < len(rr) else er["max_x"] - t["x_before"][r]
            held = p > 0 and HAS_A[t["action"][rr[p - 1]]]
            aadv = qq[HAS_A].max() - qq[~HAS_A].max()
            j = pos_of.get(r)
            us = " ".join(f"{h[j, u]:5.1f}" for u in (122, 367, 349)) if j is not None else "  n/a"
            a = int(t["action"][r])
            print(f"{p:4d} {t['x_before'][r]:4d} {dx:3d}  {SHORT[a]:4s}{'*' if t['random'][r] else ' '} {'H' if held else '.'} "
                  f"{PH[int(loc['phase'][r])]} {loc['y'][r]:3.0f} {qq.max():6.1f} | "
                  + " ".join(f"{qc[k]:5.2f}" for k in (4, 3, 2, 1, 0, 9)) + f" | {aadv:5.2f} | {us}")
