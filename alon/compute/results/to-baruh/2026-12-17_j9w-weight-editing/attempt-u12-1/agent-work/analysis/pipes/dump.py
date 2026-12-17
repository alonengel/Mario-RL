"""Print decisions of one episode with state columns.
Usage: python dump.py CALL EP [FROM] [TO]"""
import sys
import numpy as np
from common import load, SHORT, HOLDS_A

call, e = int(sys.argv[1]), int(sys.argv[2])
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
res, tr, z = load(call)
print(res["episodes"][e])
m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
print(" step    x  dx  cam scrx act    rowB  dy gnd cj js arun  qmax  a_pref  gap   top3")
for i in m:
    q = tr["q"][i]
    o = np.argsort(-q)
    top = " ".join(f"{SHORT[a]}={q[a]:.2f}" for a in o[:3])
    dx = z["dx"][i]
    rb = z["mario_row_bottom"][i]
    dy = z["dy"][i]
    flags = ("G" if z["on_ground"][i] else ".") + ("L" if z["landing"][i] else ".")
    print(f"{tr['step'][i]:5d} {tr['x_before'][i]:4d} {dx:3.0f} {z['camera_x'][i]:4d} {z['mario_screen_x'][i]:4d} "
          f"{SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '} {rb:3d} {dy:4.0f} {flags} "
          f"{'cj' if z['can_jump'][i] else '  '} {'JS' if z['jump_start'][i] else '  '} {z['a_run'][i]:3d} "
          f"{z['qmax'][i]:6.2f} {z['a_pref'][i]:7.3f} {z['qgap'][i]:5.3f} | {top}")
