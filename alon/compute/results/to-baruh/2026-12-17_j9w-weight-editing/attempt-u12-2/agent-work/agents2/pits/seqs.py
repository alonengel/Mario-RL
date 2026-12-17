"""Decision sequences of every unique pit approach: python seqs.py [PIT] (PIT = 1 or 2)."""
import sys

import numpy as np

from common import HAS_A, SHORT, trace

PIT = int(sys.argv[1]) if len(sys.argv) > 1 else 1
# unique approaches (call, episode)
APP1 = [(0, 2), (0, 9), (0, 12), (0, 17), (0, 26), (1, 2), (1, 3), (1, 10), (1, 18), (1, 20), (1, 22), (1, 26), (1, 28),
        (2, 2), (2, 7), (2, 8), (2, 11), (2, 20), (2, 26)]
APP2 = [(0, 2), (0, 17), (1, 2), (1, 10), (1, 20), (1, 22), (1, 26), (1, 28), (2, 2), (2, 7), (2, 11), (2, 20), (2, 26)]
edge = 1104 if PIT == 1 else 1376
far = 1136 if PIT == 1 else 1424
T = {c: trace(c) for c in (0, 1, 2)}
for c, e in (APP1 if PIT == 1 else APP2):
    t = T[c]
    m = np.flatnonzero(t["episode"] == e)
    x = t["x_before"][m]
    sel = m[(x >= edge - 150) & (x <= far + 40)]
    # extend to the end of the episode if it died in the pit region
    print(f"=== call {c} ep {e}  max x {x.max()}")
    rows = []
    for i in sel:
        q = t["q"][i]
        qa = q[HAS_A].max()
        qn = q[~HAS_A].max()
        nxt = i + 1 if i + 1 < len(t["x_before"]) and t["episode"][i + 1] == e else None
        dx = t["x_before"][nxt] - t["x_before"][i] if nxt is not None else 0
        rows.append(f"{t['step'][i]:4d} x{t['x_before'][i]:5d} d{dx:+3d} {SHORT[t['action'][i]]:3s}{'*' if t['random'][i] else ' '}"
                    f" Q{q.max():6.1f} A-noA{qa - qn:+6.2f} Rab-Rb{q[4] - q[3]:+6.2f}")
    for k in range(0, len(rows), 3):
        print("   " + " | ".join(rows[k:k + 3]))
