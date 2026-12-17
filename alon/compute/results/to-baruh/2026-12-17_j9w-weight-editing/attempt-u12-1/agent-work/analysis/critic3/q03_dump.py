"""Per-decision dump of games of a call, with the step-4 edits' activity.
Columns: step, x, dx (to the next decision), zone, feet row, state (gnd/asc/desc/apex/?), A held in the previous
decision, recorded action (* = random), try4 greedy, try4-without-U12 greedy, try4-without-G1R greedy, try3 greedy
(= without both), a_pref of try4, pre227, h12-veto (Left push), pre122, G1R push on R+B, which step-4 edit decides,
detected ground Goombas as centre distance dc = Goomba centre - (x + 8) (pairs/goomba.py).
Usage: python work/analysis/critic3/q03_dump.py CALL EP[,EP...] [FROM_STEP TO_STEP] [--goomba]"""
import sys

import numpy as np

from q00_lib import load, SH, apref, state_str, ZNAMES, edit_term, ROOT

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
want_g = "--goomba" in sys.argv
call, eps = int(args[0]), [int(e) for e in args[1].split(",")]
lo, hi = (int(args[2]), int(args[3])) if len(args) > 3 else (0, 10**6)
d = load(call)
tr = d["tr"]
z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
q4 = d["Q_try4"].astype(np.float64)
t12, tg = edit_term(d, "U12"), edit_term(d, "G1R")
g4 = q4.argmax(1)
g_no12, g_nog = (q4 - t12).argmax(1), (q4 - tg).argmax(1)
g3 = d["Q_try3"].astype(np.float64).argmax(1)
ap = apref(q4)
pre = d["pre4"]
for ep in eps:
    res = d["res"]["episodes"][ep]
    print(f"\ncall {call} ep {ep}: max x {res['max_x']}, length {res['length']}, end {res['end']}, "
          f"start steps {res['start_steps']}")
    m = np.flatnonzero((d["episode"] == ep) & (d["step"] >= lo) & (d["step"] <= hi))
    for i in m:
        who = []
        if g_no12[i] != g4[i]:
            who.append("U12")
        if g_nog[i] != g4[i]:
            who.append("G1R")
        dcs = ""
        if want_g:
            r = d["rows"][i]
            gs = goombas(tr["picture"][r], int(z["camera_x"][r]), z["mario_col_pred"][r])
            xb = int(d["x_before"][i])
            dcs = "dc " + " ".join(f"{cx - xb - 8:+.0f}" for cx, nb, nd in gs if cx - xb - 8 > -20)
        print(f"s{d['step'][i]:3d} x{d['x_before'][i]:5d} dx{d['dx'][i]:5.1f} {ZNAMES[d['zone'][i]]:7s} "
              f"ft{d['mario_row_bottom'][i]:3d} {state_str(d, i):4s} Ap{d['a_held_prev'][i]:2d} "
              f"rec {SH[d['action'][i]]:>3s}{'*' if d['random'][i] else ' '} g4 {SH[g4[i]]:>3s} "
              f"-U12 {SH[g_no12[i]]:>3s} -G1R {SH[g_nog[i]]:>3s} g3 {SH[g3[i]]:>3s} aP {ap[i]:+6.2f} "
              f"p227 {pre[i, 12] + 16:5.1f} veto {t12[i, 6]:5.2f} p122 {pre[i, 5] + 18.5:5.1f} rb {tg[i, 3]:5.2f} "
              f"{dcs} {('<- ' + ','.join(who)) if who else ''}")
