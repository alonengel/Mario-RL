"""Activation time-course of my units in one episode: python course.py EP FROM TO [unit ...]"""
import sys

import numpy as np

from alib import NAMES, UNITS, load_all

ep_, a0, a1 = map(int, sys.argv[1:4])
us = [int(v) for v in sys.argv[4:]] or UNITS
d = load_all()
t, h, ep, x, qmax, scr = d["t"], d["h"], d["ep"], d["x"], d["qmax"], d["scr_col"]
r = np.flatnonzero(ep == ep_)
print("pos    x  scr  act      Qmax  | " + " ".join(f"{u:>5d}" for u in us))
for p in range(a0, min(a1, len(r))):
    i = r[p]
    print(f"{p:3d} {x[i]:4d} {scr[i]:4.0f}  {NAMES[t['action'][i]]:6s}{'*' if t['random'][i] else ' '} {qmax[i]:6.1f} | "
          + " ".join(f"{h[i, u]:5.1f}" if h[i, u] > 0 else "    ." for u in us))
