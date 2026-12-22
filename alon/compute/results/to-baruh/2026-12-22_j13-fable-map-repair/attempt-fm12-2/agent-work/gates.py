"""What do the A-gate units look at? Activation on ground states, split by what is in front of Mario."""
import sys

import numpy as np

from feat import labels
from lib import load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
L = labels(t)
h, q, pic, ep = t["hidden"], t["q"], t["picture"], t["episode"]
n = len(h)
row, col = L["row"], L["col"]
non = (h > 0.05).sum(1)
wall = np.full(n, 99)   # distance to the nearest solid cell to the right in Mario's row
pit = np.full(n, 99)    # distance to the nearest missing ground cell to the right, row below Mario's feet (only when standing on row 10)
enemy = L["edist"]
for i in range(n):
    r, c = row[i], col[i]
    if r < 0:
        continue
    s = np.flatnonzero(pic[i][r, c + 1:] == 1)
    if len(s):
        wall[i] = s[0] + 1
    if r + 1 <= 12:
        s = np.flatnonzero(pic[i][r + 1, c + 1:] != 1)
        if len(s):
            pit[i] = s[0] + 1
prev_air = np.zeros(n, bool)
prev_air[1:] = ~L["below"][:-1] & (ep[1:] == ep[:-1])
dx = np.zeros(n)
dx[1:] = t["x_before"][1:] - t["x_before"][:-1]
dx[t["step"] == 0] = 0
ground = L["ok"] & L["below"] & (L["drow"] >= 0) & (non >= 20)
units = [int(v) for v in sys.argv[1:]] or [38, 280, 256, 288, 155, 482, 99, 403, 511, 118, 257, 88]
conds = {
    "all ground (alive)": ground,
    "enemy<=2": ground & (enemy <= 2), "enemy 3-4": ground & (enemy >= 3) & (enemy <= 4), "enemy 5-6": ground & (enemy >= 5) & (enemy <= 6),
    "wall 1": ground & (wall == 1), "wall 2": ground & (wall == 2), "wall 3-4": ground & (wall >= 3) & (wall <= 4),
    "pit 1": ground & (pit == 1), "pit 2": ground & (pit == 2), "pit 3-4": ground & (pit >= 3) & (pit <= 4),
    "nothing<=6": ground & (enemy > 6) & (wall > 6) & (pit > 6),
    "just landed": ground & prev_air, "on ground before": ground & ~prev_air,
    "fast dx>=8": ground & (dx >= 8), "slow dx<4": ground & (dx < 4),
    "row 10 (floor)": ground & (row == 10), "row<10 (up high)": ground & (row < 10),
}
print("condition".ljust(20), "n".rjust(5), " ".join(f"u{u:<9d}" for u in units), "  A-chosen")
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
for k, m in conds.items():
    if m.sum() == 0:
        continue
    cells = " ".join(f"{np.mean(h[m, u] > 0.05):.2f}/{h[m, u].mean():5.2f}" for u in units)
    print(k.ljust(20), str(m.sum()).rjust(5), cells, f"  {np.mean(q[m][:, A].max(1) > q[m][:, N].max(1)):.2f}")
