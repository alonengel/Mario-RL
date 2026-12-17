"""When does the gap-2-3 Goomba appear, and how does it move afterwards? For each game of a call: the first rows where
it is detected (Mario x, camera, Goomba left edge) and its left edge over the following decisions.
Usage: python work/analysis/gap23/g05_spawn.py CALL [N]"""
import sys
import numpy as np
from g23lib import load, HERE

call = int(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
res, tr, z = load(call)
g = dict(np.load(HERE / f"goomba_{call:03d}.npz"))
ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
cam = z["camera_x"]
for e in range(30):
    m = np.flatnonzero(ep == e)
    k = m[np.isfinite(g["lx"][m])]
    if len(k) == 0:
        continue
    i0 = k[0]
    seq = []
    for i in range(i0, min(i0 + N, m[-1] + 1)):
        seq.append("." if np.isnan(g["lx"][i]) else f"{g['lx'][i]:.0f}")
    print(f"e{e:2d} first seen s{st[i0]} Mario x {xb[i0]} cam {cam[i0]} (right edge {cam[i0]+256}): " + " ".join(seq))
