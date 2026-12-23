import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples, template_at
np.set_printoptions(linewidth=250, suppress=True, precision=2)
call, ep, s, code = samples([0])
t = load_trace(0)
grid = np.arange(0, 1272, 12.0)
T = np.array([template_at(sc, call, ep, s, code)[0] for sc in grid])
N = np.array([template_at(sc, call, ep, s, code)[1] for sc in grid])
print("games per template:", N.astype(int))
# template-to-template distances: for each template, the nearest template that is more than 60 px away
D = np.linalg.norm(T[:, None] - T[None], axis=2)
far = np.abs(grid[:, None] - grid[None]) > 60
Dm = np.where(far, D, np.inf)
print("template s | norm | nearest far template s | its distance | distance to next neighbour (12 px)")
for i, sc in enumerate(grid):
    j = Dm[i].argmin()
    nb = D[i, i + 1] if i + 1 < len(grid) else float("nan")
    flag = "  <-- alias" if Dm[i, j] < 4 else ""
    print(f"{sc:6.0f} {np.linalg.norm(T[i]):5.2f}  {grid[j]:6.0f} {Dm[i, j]:5.2f}   {nb:5.2f}{flag}")
