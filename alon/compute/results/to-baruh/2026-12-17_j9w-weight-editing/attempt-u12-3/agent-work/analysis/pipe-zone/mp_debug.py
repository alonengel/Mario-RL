"""Debug the Mario position estimate for given decisions: python mp_debug.py EP p1,p2,..."""
import sys

import numpy as np

from mario_pos import estimate, find_pipes
from pz import HERE, load_trace

e = int(sys.argv[1])
ps = [int(v) for v in sys.argv[2].split(",")]
t, _ = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
rows = np.flatnonzero(t["episode"] == e)
for p in ps:
    i = rows[p]
    pic = t["picture"][i]
    x = int(t["x_before"][i])
    print(f"ep {e} pos {p} x {x}: pipes {find_pipes(pic)} est {estimate(pic, x)} -> scroll {mp['scroll'][i]:.1f} "
          f"mcol {mp['mcol'][i]:.1f} top {mp['top'][i]}")
