"""Specific decisions in the step-7 trace where A stayed held while landing on a pipe / stair top: unit activations and Q margins."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(10)
H = t["hidden"]; Q = t["q"]; x = t["x_before"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
for e_, x0, x1 in ((20, 570, 640), (7, 2395, 2446), (26, 575, 680)):
    print(f"episode {e_}:")
    for i in np.flatnonzero((t["episode"] == e_) & (x >= x0) & (x <= x1)):
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        mr, mc = ms[0] if len(ms) else (-1, -1)
        q = Q[i]; o = np.argsort(-q)[:3]
        wish = q[J].max() - q[NJ].max()
        print(f"   x{x[i]} M({mr},{mc}) act {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} | " + ", ".join(f"{ACT[k]} {q[k]:.1f}" for k in o) + f" | A-wish {wish:+.1f} | low {H[i, 0]:.2f} high {H[i, 1]:.2f} rise {H[i, 3]:.2f} pit {H[i, 4]:.2f} edge {H[i, 7]:.2f}")
