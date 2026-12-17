"""goomba1: list rows where unit U >= THR (optionally x range), with state, gap, action, dA (best A - best noA), Rab-Rb, Ra-Rb.
python list_unit.py U THR [XLO XHI]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
L = np.load(OUT / "loc.npz")
G = np.load(OUT / "groups.npz")
gap = G["gap"]
bot = L["m_bot"]
u = int(sys.argv[1]); thr = float(sys.argv[2])
xlo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
xhi = int(sys.argv[4]) if len(sys.argv) > 4 else 99999
rows = np.flatnonzero((H[:, u] >= thr) & (x >= xlo) & (x <= xhi))
print(f"unit {u} >= {thr}: {len(rows)} rows")
for i in rows:
    st = "?" if bot[i] < 0 else ("G" if bot[i] >= 71 else f"air{72 - bot[i]}")
    if not (100 <= x[i] <= 430):
        st = "-"
    prevA = HASA[act[i - 1]] if i > 0 and ep[i - 1] == ep[i] else False
    dA = q[i][HASA].max() - q[i][~HASA].max()
    print(f"  ep {ep[i]:2d} (max {res['episodes'][ep[i]]['max_x']:4d}) s{step[i]:4d} x{x[i]:5d} {st:6s} gap {gap[i]:6.1f} act {NAMES[act[i]]:>3s}{'*' if rnd[i] else ' '} prevA {int(prevA)} "
          f"u={H[i, u]:5.1f} dA {dA:+6.2f} Rab-Rb {q[i][4] - q[i][3]:+6.2f} Ra-Rb {q[i][2] - q[i][3]:+6.2f} Qmax {q[i].max():6.1f}")
