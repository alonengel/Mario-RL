"""Last decisions of episodes that died near an enemy: unit 337, the A-margin, and what a veto would change.
python work/tail337.py CALL K ep ep ..."""
import sys

import numpy as np

from conv import head
from lib import ACT
from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call, K = int(sys.argv[1]), int(sys.argv[2])
eps = [int(v) for v in sys.argv[3:]]
f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
w = dict(np.load(f"log/calls/{call:03d}/weights.npz"))
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
q, h = head(w, f)
for e in eps:
    m = np.flatnonzero(t["episode"] == e)[-K:]
    print(f"ep {e}:")
    for j in m:
        mA = q[j][A].max() - q[j][N].max()
        state = "stand" if stand[j] else ("rise" if rk[j] >= 0 else "air")
        print(f"   x{t['x_before'][j]:5d} row {L['row'][j]:2d} {state:5s} enemy {L['edist'][j]:2d}  {ACT[t['action'][j]]:6s}{'*' if t['random'][j] else ' '} A-margin {mA:+6.2f}  u337 {h[j, 337]:5.2f}  u218 {h[j, 218]:5.2f} u150 {h[j, 150]:5.2f} u162 {h[j, 162]:5.2f} u475 {h[j, 475]:5.2f} u335 {h[j, 335]:5.2f}")
