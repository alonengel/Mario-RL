"""The decision where the pipe-2 jump is cut: Mario at row 6 above pipe 2 (x 600..612), rising.  Q values, rise bonus, release units.
usage: a61.py CALL"""
import sys
import numpy as np
from common import *
from edits import RISE_UNITS
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t, r = load_trace(call)
res = {e["episode"]: e for e in r["episodes"]}
H = t["hidden"]
for e in range(30):
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= 598) & (t["x_before"] <= 624))
    for i in idx:
        p = t["picture"][i]; ms = np.argwhere(p == 3)
        if len(ms) == 0 or i == 0: continue
        mr, mc = ms[0]
        pp = t["picture"][i - 1]; pm = np.argwhere(pp == 3)
        if len(pm) == 0 or pm[0][0] <= mr: continue          # only rising decisions
        if mr not in (5, 6): continue
        q = t["q"][i]; o = np.argsort(-q)[:3]
        bonus = sum(k * H[i, u] for u, k in RISE_UNITS.items())
        out = "DIED" if res[e]["max_x"] < 720 else "ok  "
        print(f"ep {e:2d} {out} x{t['x_before'][i]} M({mr},{mc}) act {ACT[t['action'][i]]}{'*' if t['random'][i] else ''} | " + ", ".join(f"{ACT[k]} {q[k]:.1f}" for k in o)
              + f" | rise bonus {bonus:.1f} [" + " ".join(f"{u}:{H[i, u]:.1f}" for u in RISE_UNITS if H[i, u] > 0) + f"] | low {H[i, 0]:.2f} high {H[i, 1]:.2f}")
