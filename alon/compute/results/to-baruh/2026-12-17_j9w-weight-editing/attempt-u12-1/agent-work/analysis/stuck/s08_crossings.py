"""Find pipe crossings and failed attempts in call 0.
Usage: python work/analysis/stuck/s08_crossings.py PIPE_X  (e.g. 736 for pipe 3, 912 for pipe 4, 608 for pipe 2)
For each episode, finds the first decision where x_before > PIPE_X + 4 (crossed), prints the 14 decisions before it
(action, A-held run, feet row, Q max) and marks the jump start (a decision holding A after a decision without A, on ground).
Also lists episodes that reached PIPE_X - 20 but never crossed."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

SHORT = ["0", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
HOLDS_A = np.isin(np.arange(12), [2, 4, 5, 7, 9])
px = int(sys.argv[1])
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"], tr["action"], tr["random"]
qmax = tr["q"].max(1)
H = tr["hidden"].astype(np.float32)
for e in range(30):
    m = np.flatnonzero(ep == e)
    reached = np.flatnonzero(xb[m] >= px - 20)
    if len(reached) == 0:
        continue
    cross = np.flatnonzero(xb[m] > px + 4)
    first_near = reached[0]
    if len(cross) == 0:
        print(f"ep {e:2d}: reached {px-20} at step {st[m[first_near]]}, NEVER crossed (end {res['episodes'][e]['end']}, max {res['episodes'][e]['max_x']})")
        continue
    c = cross[0]
    stuck_before = int((qmax[m[first_near:c]] < 5).sum())
    print(f"ep {e:2d}: first near {px-20} at step {st[m[first_near]]}, crossed at step {st[m[c]]} "
          f"({st[m[c]] - st[m[first_near]]} decisions later, {stuck_before} stuck rows in between)")
    for k in range(max(0, c - 14), c + 1):
        i = m[k]
        js = "JUMP" if (z["jump_start"][i]) else ""
        print(f"     {st[i]:4d} x {xb[i]:4d} feet {z['mario_row_bottom'][i]:3d} g{int(z['on_ground'][i])} ap{z['a_held_prev'][i]:2d} "
              f"{SHORT[act[i]]:>3s}{'*' if rnd[i] else ' '} q {qmax[i]:6.2f} h349 {H[i,349]:5.1f} h367 {H[i,367]:5.1f} {js}")
