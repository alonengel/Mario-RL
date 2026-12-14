"""Statistics: how fast enemies move (level tile of each enemy cell over time).   enemy_speed.py CALL EPISODE [a:b]"""
import sys

import numpy as np

call, e = sys.argv[1], int(sys.argv[2])
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, pic = t["episode"], t["step"], t["x_before"], t["picture"]
idx = np.flatnonzero(ep == e)
if len(sys.argv) > 3:
    a, b = sys.argv[3].split(":")
    idx = idx[int(a) if a else None:int(b) if b else None]
prev = None
for i in idx:
    p = pic[i]
    my, mx = np.nonzero(p == 3)
    if len(my) == 0:
        continue
    mcol = int(mx[my.argmax()])
    mtile = (int(x[i]) + 8) // 16
    t0 = mtile - mcol
    en = sorted((int(c) + t0, int(r)) for r, c in zip(*np.nonzero(p == 2)))
    cur = (mtile, tuple(en))
    if cur != prev:
        print(f"step {step[i]:4d} x {x[i]:4d} mario tile {mtile} row {int(my.max())} col {mcol} enemies (tile,row) {en}")
    prev = cur
