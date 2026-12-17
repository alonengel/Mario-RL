"""Per-decision dump of one episode in an x window (default x >= 950), with state columns.
Usage: python dump.py CALL EP [XLO] [XHI]
Columns: step, x_before, dx (to next), camera, action (* = random), feet row (mario_row_bottom), dy, flags
(G on_ground, L landing, a airborne), cj can_jump, JS jump_start, a_run, qmax, a_pref, gap, top-3 Q."""
import sys
import numpy as np
from pitlib import load, SHORT, PIT1, PIT2

call, e = int(sys.argv[1]), int(sys.argv[2])
xlo = int(sys.argv[3]) if len(sys.argv) > 3 else 950
xhi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
res, tr, z = load(call)
print(res["episodes"][e], "pits", PIT1, PIT2)
m = np.flatnonzero(tr["episode"] == e)
xb = tr["x_before"][m]
first = np.flatnonzero(xb >= xlo)
if not len(first):
    sys.exit("never reaches xlo")
m = m[first[0]:]
m = m[tr["x_before"][m] < xhi]
print(" step    x  dx  cam  act   row  dy  fl   cj js arun   qmax  a_pref   gap  | top3")
for i in m:
    q = tr["q"][i]
    o = np.argsort(-q)
    top = " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:3])
    dx = z["dx"][i]
    rb = z["mario_row_bottom"][i]
    dy = z["dy"][i]
    fl = ("G" if z["on_ground"][i] else "a") + ("L" if z["landing"][i] else ".") + ("r" if z["mario_reliable"][i] else "?")
    print(f"{tr['step'][i]:5d} {tr['x_before'][i]:4d} {dx:3.0f} {z['camera_x'][i]:4d} {SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '}"
          f" {rb:3d} {dy:3.0f} {fl} {'cj' if z['can_jump'][i] else '  '} {'JS' if z['jump_start'][i] else '  '} {z['a_run'][i]:3d}"
          f" {z['qmax'][i]:6.2f} {z['a_pref'][i]:7.3f} {z['qgap'][i]:5.3f} | {top}")
