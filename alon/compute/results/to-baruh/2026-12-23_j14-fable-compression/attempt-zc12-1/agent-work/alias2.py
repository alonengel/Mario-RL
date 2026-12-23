import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples, template_at
np.set_printoptions(linewidth=250, suppress=True, precision=2)
calls = [int(c) for c in sys.argv[1:]] or [0, 1, 2, 3]
call, ep, s, code = samples(calls)
grid = np.arange(0, np.floor(s.max()), 12.0)
T, N = [], []
for sc in grid:
    tpl, n = template_at(sc, call, ep, s, code); T.append(tpl); N.append(n)
T = np.array(T); N = np.array(N)
np.save("work/grid_T.npy", T); np.save("work/grid_s.npy", grid)
D = np.linalg.norm(T[:, None] - T[None], axis=2)
nbr = np.r_[D[0, 1], (np.diag(D, 1)[:-1] + np.diag(D, 1)[1:]) / 2, D[-1, -2]]
far = np.abs(grid[:, None] - grid[None]) > 100
print("s | games | nbr(12px) | confusable far places (distance < 1.6 x local 12-px step, or < 1.3): s(d)")
for i, sc in enumerate(grid):
    thr = max(1.6 * nbr[i], 1.3)
    js = np.flatnonzero(far[i] & (D[i] < thr))
    if len(js):
        js = js[np.argsort(D[i, js])][:6]
        print(f"{sc:6.0f} {N[i]:3d} {nbr[i]:5.2f}   " + "  ".join(f"{grid[j]:.0f}({D[i,j]:.2f})" for j in js))
