"""Last N decisions of several episodes with stuck-unit activations (where do the stuck units fire beyond pipe 4?).
Usage: python work/analysis/stuck/s21_lastunits.py N EP [EP ...]
Also prints, for x > 950 over all episodes, rows where h367 > 3 or h379 > 7 (stuck-like states in later level parts)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, SHORT  # noqa: E402

D = load(0)
H, Q, z, ep, st, xb = D["H"], D["Q"], D["z"], D["ep"], D["st"], D["xb"]
tr = D["tr"]
act = tr["action"][D["rows"]]
rnd = tr["random"][D["rows"]]
n = int(sys.argv[1])
for e in map(int, sys.argv[2:]):
    m = np.flatnonzero(ep == e)
    print(D["res"]["episodes"][e])
    for i in m[-n:]:
        print(f"  {st[i]:4d} x {xb[i]:4d} feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} {SHORT[act[i]]:>3s}{'*' if rnd[i] else ' '} "
              f"qmax {Q[i].max():6.2f} greedy {SHORT[Q[i].argmax()]:>3s} | h349 {H[i,349]:5.1f} h367 {H[i,367]:5.1f} h379 {H[i,379]:5.1f}")
m = (xb > 950) & ((H[:, 367] > 3) | (H[:, 379] > 7))
print(f"rows with x>950 and (h367>3 or h379>7): {m.sum()} of {(xb > 950).sum()}")
for i in np.flatnonzero(m)[:40]:
    print(f"  ep {ep[i]:2d} {st[i]:4d} x {xb[i]:4d} qmax {Q[i].max():6.2f} greedy {SHORT[Q[i].argmax()]:>3s} h367 {H[i,367]:5.1f} h379 {H[i,379]:5.1f} RA def {Q[i].max()-Q[i,2]:.2f}")
