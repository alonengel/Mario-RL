"""Per-decision table for every unique pit approach, with Mario's feet row from the tracker.
python table.py PIT  -> prints the table; also saves approaches_PIT.npz (rows used later)."""
import sys
from pathlib import Path

import numpy as np

from common import HAS_A, SHORT, trace

HERE = Path(__file__).resolve().parent
PIT = int(sys.argv[1]) if len(sys.argv) > 1 else 1
APP1 = [(0, 2), (0, 9), (0, 12), (0, 17), (0, 26), (1, 2), (1, 3), (1, 10), (1, 18), (1, 20), (1, 22), (1, 26), (1, 28),
        (2, 2), (2, 7), (2, 8), (2, 11), (2, 20), (2, 26)]
APP2 = [(0, 2), (0, 17), (1, 2), (1, 10), (1, 20), (1, 22), (1, 26), (1, 28), (2, 2), (2, 7), (2, 11), (2, 20), (2, 26)]
edge = 1104 if PIT == 1 else 1376
far = 1136 if PIT == 1 else 1424
T = {c: trace(c) for c in (0, 1, 2)}
TR = {c: np.load(HERE / f"track_{c}.npz") for c in (0, 1, 2)}


def phase(b, bprev):
    if not np.isfinite(b):
        return "?"
    if b >= 74:
        return "P"  # below ground level: falling into the pit
    if b >= 71:
        return "G"
    if np.isfinite(bprev):
        if b < bprev:
            return "u"
        if b > bprev:
            return "d"
    return "^"


for c, e in (APP1 if PIT == 1 else APP2):
    t, tr = T[c], TR[c]
    m = np.flatnonzero(t["episode"] == e)
    x = t["x_before"][m]
    sel = m[(x >= edge - 130) & (x <= far + 30)]
    print(f"=== call {c} ep {e}  (max x {x.max()})")
    out = []
    for i in sel:
        q = t["q"][i]
        a = t["action"][i]
        prev_a = t["action"][i - 1] if t["episode"][i - 1] == e else 0
        b = tr["bottom"][i]
        bp = tr["bottom"][i - 1]
        ph = phase(b, bp)
        nxt = i + 1 if i + 1 < len(t["x_before"]) and t["episode"][i + 1] == e else None
        dx = t["x_before"][nxt] - t["x_before"][i] if nxt is not None else 0
        jump = ""
        if HAS_A[a] and not HAS_A[prev_a]:
            jump = "JUMP" if ph == "G" else "press(air)"
        if (not HAS_A[a]) and HAS_A[prev_a]:
            jump = "release"
        qa, qn = q[HAS_A].max(), q[~HAS_A].max()
        out.append(f"   {t['step'][i]:4d} x{t['x_before'][i]:5d}({t['x_before'][i] - edge:+4d}) d{dx:+3d} feet {b:3.0f}{ph} "
                   f"{SHORT[a]:3s}{'*' if t['random'][i] else ' '} A-noA {qa - qn:+6.2f} {jump}")
    print("\n".join(out))
