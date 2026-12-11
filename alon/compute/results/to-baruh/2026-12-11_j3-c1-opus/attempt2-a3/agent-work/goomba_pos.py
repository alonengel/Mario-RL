"""Locate ground-level Goombas ahead of Mario in each traced picture: dark feet (< 70) on picture row 72
(top line of the ground), at columns right of Mario.  Writes work/goomba_CALL.npz with
gcol (N,) = picture column of the nearest dark-feet blob ahead (or -1), gcount (N,) = number of blobs ahead.
usage: goomba_pos.py CALL
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1])
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
pics = t["picture"]
N = len(pics)
gcol = np.full(N, -1)
gcount = np.zeros(N, int)
for i in range(N):
    row = pics[i, 72, :].astype(int)
    up = pics[i, 68:72, :].astype(int).min(axis=0)
    dark = (row < 70) & (up < 125)  # dark feet with a non-sky body right above
    dark[:40] = False  # only ahead of / under Mario (Mario's sprite is ~cols 38-44)
    cols = np.flatnonzero(dark)
    if cols.size == 0:
        continue
    blobs = [[cols[0]]]
    for c in cols[1:]:
        if c - blobs[-1][-1] <= 3:
            blobs[-1].append(c)
        else:
            blobs.append([c])
    gcol[i] = blobs[0][0]
    gcount[i] = len(blobs)
np.savez(ROOT / "work" / f"goomba_{call:03d}.npz", gcol=gcol, gcount=gcount)
print("frames with a goomba-like blob ahead:", (gcol >= 0).mean().round(3))
