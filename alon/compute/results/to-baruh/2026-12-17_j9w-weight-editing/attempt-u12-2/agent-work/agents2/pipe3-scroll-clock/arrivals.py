"""Per arrival at the face of pipe 3/4 (unique trajectories over traces 000-002): the decisions 2 before arrival to 6
after, with height, stack scroll, z349, S3 and some 'static' features, to see how the camera clock looks."""
import hashlib

import numpy as np

from common import ME, SHORT, load_call

FEATS = [2538, 2530, 2768, 1894, 228, 2781, 2382]
seen = set()
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    ep, st, x, act, rnd = d["episode"], d["step"], d["x_before"], d["action"], d["random"]
    face, k = g["face"], g["k"]
    for i in np.flatnonzero(((face == 3) | (face == 4)) & (k == 0)):
        key = hashlib.md5(d["picture"][i].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        e = ep[i]
        rows = np.flatnonzero(ep == e)
        j = np.searchsorted(rows, i)
        print(f"--- call {c} ep {e} pipe {face[i]} arrival step {st[i]}")
        print("   k step   x act   hgt scr  z349   S3 | " + " ".join(f"{f:5d}" for f in FEATS) + " | RAB-RB RAB-best'")
        for q in range(max(0, j - 2), min(len(rows), j + 7)):
            r = rows[q]
            kk = q - j
            print(f"  {kk:2d} {st[r]:4d} {x[r]:4d} {SHORT[act[r]]:4s}{'*' if rnd[r] else ' '}{T['height'][r]:4.0f} "
                  f"{T['scroll'][r]:3.0f} {T['zc'][r, 349]:5.1f} {T['S3'][r]:5.1f} | "
                  + " ".join(f"{d['feat'][r, f]:5.2f}" for f in FEATS)
                  + f" | {T['qc'][r, 4] - T['qc'][r, 3]:6.1f} {T['qc'][r, 4] - np.delete(T['qc'][r], 4).max():6.1f}")
