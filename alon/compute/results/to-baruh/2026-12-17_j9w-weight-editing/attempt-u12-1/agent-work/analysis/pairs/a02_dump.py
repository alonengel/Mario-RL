"""Per-decision dump of one episode in an x window: state, recorded Q ranking, a_pref, and dark column runs in the
ground band (rows 62-72; Goomba feet/eyes) in level x and relative to Mario's x (left edge).
Usage: python work/analysis/pairs/a02_dump.py CALL EP XLO XHI"""
import sys
import numpy as np
from pairlib import load, short, ground_dark_runs

call, e, xlo, xhi = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
res, tr, z = load(call)
print(res["episodes"][e])
m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= xlo) & (tr["x_before"] <= xhi))
for i in m:
    q = tr["q"][i]
    od = np.argsort(-q)
    xb = int(tr["x_before"][i])
    cam = int(z["camera_x"][i])
    runs = ground_dark_runs(tr["picture"][i], cam)
    rs = " ".join(f"[{a:.0f}-{b:.0f}({a - xb:+.0f}) r{t}-{bt}]" for a, b, t, bt in runs)
    st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
    print(f"s{tr['step'][i]:4d} x{xb:5d} dx{z['dx'][i]:+5.1f} cam{cam:5d} {short(tr['action'][i]):3s}{'*' if tr['random'][i] else ' '} "
          f"ft{z['mario_row_bottom'][i]:3d}{st}{'J' if z['can_jump'][i] else ' '} Ap{int(z['a_held_prev'][i]):+d} "
          f"aP{z['a_pref'][i]:+6.2f} q{q.max():6.1f} {short(od[0])}/{short(od[1])}/{short(od[2])} "
          f"gap{q[od[0]] - q[od[1]]:5.2f} | {rs}")
