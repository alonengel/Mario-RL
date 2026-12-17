"""ASCII view of a picture region: python ascii.py EP STEP [r0 r1 c0 c1]
symbols: '.'=137 sky, ' '=135..139 near-sky, '#'>170, '+' 140..170, 'o' 100..134, '@' <100"""
import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, x = t["episode"], t["step"], t["x_before"]
e, s = int(sys.argv[1]), int(sys.argv[2])
r0, r1, c0, c1 = (int(v) for v in sys.argv[3:7]) if len(sys.argv) > 3 else (0, 84, 0, 84)
i = np.flatnonzero((ep == e) & (step == s))[0]
p = t["picture"][i].astype(int)
print("x_before", x[i], "action", t["action"][i])
print("    " + "".join(str((c // 10) % 10) for c in range(c0, c1)))
print("    " + "".join(str(c % 10) for c in range(c0, c1)))


def sym(v):
    if v == 137:
        return "."
    if 135 <= v <= 139:
        return " "
    if v > 170:
        return "#"
    if v >= 140:
        return "+"
    if v >= 100:
        return "o"
    return "@"


for r in range(r0, r1):
    print(f"{r:3d} " + "".join(sym(v) for v in p[r, c0:c1]))
