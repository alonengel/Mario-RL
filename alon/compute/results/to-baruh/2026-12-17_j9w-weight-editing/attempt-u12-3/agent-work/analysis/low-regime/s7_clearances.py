"""Unit activations while Mario passes pipe 2 / 3 / 4 successfully vs. when he is blocked.

For every episode whose running max passes a pipe's block point + 20, print the rows around the passage.
"""
import numpy as np

from lr_common import HERE, NAMES, basic

d = basic()
g = np.load(HERE / "geometry.npz")
h, qmax, x, ep, pos, act, rnd = d["h"], d["qmax"], d["x"], d["ep"], d["pos"], d["act"], d["rnd"]
mx, g3 = g["mx"], g["g3"]
U = [349, 367, 137, 432, 463, 322, 379, 335, 244, 129, 329]
print("cols: pos x mx g3 act Qmax | " + " ".join(f"u{u}" for u in U))
for block in (594, 722, 898):
    print(f"\n===== pipe with block point {block}")
    for e in range(30):
        rows = np.flatnonzero(ep == e)
        xe = x[rows]
        if xe.max() < block + 20:
            continue
        # first row beyond block + 20
        k = np.flatnonzero(xe > block + 20)[0]
        lo = max(0, k - 9)
        sel = rows[lo:k + 2]
        print(f"-- ep {e} (passes at pos {k})")
        for r in sel:
            print(f"  {pos[r]:4d} {x[r]:4d} {mx[r]:6.1f} {g3[r]:5.1f} {NAMES[act[r]]:6s}{'*' if rnd[r] else ' '} {qmax[r]:6.1f} | "
                  + " ".join(f"{h[r, u]:5.1f}" for u in U))
