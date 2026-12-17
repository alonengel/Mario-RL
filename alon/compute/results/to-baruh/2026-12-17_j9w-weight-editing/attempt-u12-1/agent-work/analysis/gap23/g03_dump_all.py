"""Dump every game of a call in the pipe-2/3 window to work/analysis/gap23/dumps_CALL.txt (uses g02_dump format).
Rows from the first decision with x >= XLO to the last decision with x <= XHI (default 480-760).
Usage: python work/analysis/gap23/g03_dump_all.py CALL [XLO XHI]"""
import sys
import numpy as np
from g23lib import load, HERE, SHORT, vstate
from g02_dump import objs_of

call = int(sys.argv[1])
xlo = int(sys.argv[2]) if len(sys.argv) > 2 else 480
xhi = int(sys.argv[3]) if len(sys.argv) > 3 else 760
res, tr, z = load(call)
o = dict(np.load(HERE / f"objs_{call:03d}.npz"))
out = []
for e in range(30):
    m = np.flatnonzero(tr["episode"] == e)
    xb_all = tr["x_before"][m]
    sel = m[(xb_all >= xlo) & (xb_all <= xhi)]
    r = res["episodes"][e]
    out.append(f"===== call {call} ep {e}: max_x {r['max_x']} end {r['end']} length {r['length']} start_steps {r['start_steps']}")
    if len(sel) == 0:
        out.append("  (no rows in the window)")
        continue
    for i in range(sel[0], sel[-1] + 1):
        q = tr["q"][i]
        od = np.argsort(-q)
        xb = tr["x_before"][i]
        objs = " ".join(f"[{t[5]:.0f}-{t[6]:.0f}({t[5]-xb:+.0f}) r{t[2]}-{t[3]} n{t[4]}]" for t in objs_of(o, i))
        dx = z["dx"][i]
        out.append(f"s{tr['step'][i]:4d} x{xb:5d} dx{dx:+5.1f} {SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} "
                   f"ft{z['mario_row_bottom'][i]:3d}{vstate(z, i)}{'J' if z['can_jump'][i] else ' '} ar{z['a_run'][i]:2d} "
                   f"aP{z['a_pref'][i]:+6.2f} q{q.max():6.1f} {SHORT[od[0]]}/{SHORT[od[1]]} gap{q[od[0]]-q[od[1]]:5.2f} | {objs}")
(HERE / f"dumps_{call:03d}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"wrote dumps_{call:03d}.txt ({len(out)} lines)")
