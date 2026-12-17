"""goomba1: per-decision table for x in [LO, HI]: action, Mario feet row, goomba gap, Q summary.
python table.py [LO HI] [EPS]
cols: step x act  A?  top-bot(feet) state  ggap(px)  Qmax  dA = max_A Q - max_noA Q (A-actions: 2,4,5,7,9)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
HASA = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
res = json.loads((ROOT / "log" / "calls" / "000" / "result.json").read_text())
ep, step, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
L = np.load(OUT / "loc.npz")
PX = 256 / 84.0
lo = int(sys.argv[1]) if len(sys.argv) > 1 else 140
hi = int(sys.argv[2]) if len(sys.argv) > 2 else 335
eps = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(30)


def state(i):
    b = L["m_bot"][i]
    if b < 0:
        return "?"
    if b >= 71:
        return "G"  # ground
    return "air%d" % (72 - b)


for e in eps:
    r = res["episodes"][e]
    m = np.flatnonzero(ep == e)
    k = [i for i in m if lo <= x[i] <= hi]
    if not k:
        continue
    print(f"=== ep {e} max_x {r['max_x']} {r['end']}")
    for i in range(k[0], min(k[-1] + 2, m[-1] + 1)):
        gl = L["g_l"][i]
        gap = (gl * PX + L["cam"][i]) - (x[i] + 13) if gl >= 0 else np.nan
        qa = q[i][HASA].max(); qn = q[i][~HASA].max()
        prevA = HASA[act[i - 1]] if i > m[0] else False
        tag = ""
        if HASA[act[i]] and not prevA:
            tag = "PRESS"
        print(f"  {step[i]:3d} x{x[i]:4d} {SHORT[act[i]]:>3s}{'*' if rnd[i] else ' '} {'A' if HASA[act[i]] else '.'} "
              f"rows {L['m_top'][i]:3d}-{L['m_bot'][i]:3d} {state(i):6s} gap {gap:6.1f}  Qmax {q[i].max():6.1f}  dA {qa - qn:+6.2f} {tag}")
