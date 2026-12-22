"""The block row before the Goomba pairs (x 1860..1950): decisions while standing on the blocks (row 6) and while dropping off.
Q values, A-wish and the hand-made units, step-7 trace (call 10)."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(10)
res = {e["episode"]: e for e in r["episodes"]}
H = t["hidden"]; Q = t["q"]; x = t["x_before"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
for e_ in range(30):
    idx = np.flatnonzero((t["episode"] == e_) & (x >= 1840) & (x <= 1960))
    if len(idx) == 0: continue
    rows_ = [np.argwhere(t["picture"][i] == 3)[0][0] if (t["picture"][i] == 3).any() else -1 for i in idx]
    if 6 not in rows_ and 5 not in rows_: continue
    print(f"episode {e_} (max x {res[e_]['max_x']}):")
    for i in idx:
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        if len(ms) == 0: continue
        mr, mc = ms[0]
        sup = "g" if (mr + 1 <= 12 and p[mr + 1, mc] == 1) else "a"
        en = sorted(set(int(c - mc) for rr in (9, 10) for c in np.flatnonzero(p[rr] == 2) if -2 <= c - mc <= 7))
        q = Q[i]; o = np.argsort(-q)[:3]
        print(f"   x{x[i]} ({mr},{mc}){sup} e{en} act {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} | " + ", ".join(f"{ACT[k]} {q[k]:.1f}" for k in o) + f" | A-wish {q[J].max() - q[NJ].max():+.1f} | low {H[i, 0]:.1f} high {H[i, 1]:.1f} rise {H[i, 3]:.1f}")
