"""Where does time go? Decisions spent per x zone, per episode (median, max, number of episodes with a long stay).
python work/waits.py CALL"""
import sys

import numpy as np

from lib import load

call = sys.argv[1]
res, t = load(call)
x, ep = t["x_before"], t["episode"]
zones = [(0, 380, "start / first Goomba"), (380, 520, "pipe 1"), (520, 640, "pipe 2"), (640, 740, "foot of pipe 3"), (740, 910, "pipe 3 -> 4"), (910, 1100, "pipe 4 -> pit 1"),
         (1100, 1380, "pit 1 -> pit 2"), (1380, 1700, "pit 2 -> 1700"), (1700, 2110, "1700 -> stairs 1"), (2110, 2200, "stairs 1"), (2200, 2236, "valley"),
         (2236, 2320, "stairs 1 down"), (2320, 2405, "stairs 2 up"), (2405, 2480, "top / pit 3"), (2480, 2800, "pit 3 -> last pipe"), (2800, 2890, "last pipe"), (2890, 3200, "last stairs / flag")]
print("zone | episodes that got there | decisions: median, 90th pct, max | episodes with more than 60 decisions")
for lo, hi, name in zones:
    cnt = np.array([((ep == e) & (x >= lo) & (x < hi)).sum() for e in range(30)])
    got = cnt > 0
    if got.sum() == 0:
        continue
    c = cnt[got]
    print(f"{name:22s} {got.sum():3d} | {np.median(c):5.0f} {np.percentile(c, 90):5.0f} {c.max():5d} | {int((c > 60).sum())}")
print("total decisions:", len(x), " mean per episode:", len(x) / 30)
