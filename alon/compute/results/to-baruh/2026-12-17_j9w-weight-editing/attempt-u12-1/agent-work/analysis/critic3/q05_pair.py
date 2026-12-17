"""Post-pit-2 Goomba pair (x ~1424-1600): every arrival of a call, per decision, with the step-4 edits and the E122 vote.
Columns: step, x, dx, feet, state, J = jump start (state table), A held before, recorded action (* random), try4 greedy,
greedy without G1R, greedy without U12, greedy without the E122 vote (9.weight[5,122] = 0.6), a_pref (try4), pre122,
G1R push on R+B, detected ground Goombas dc = Goomba centre - (x + 8) (pairs/goomba.py).
Summary per arrival: first jump start at x >= 1440 (x, dc1), decided by G1R / E122, outcome (passed = max x > 1560).
Also: for every ground row in PAIR with a detected Goomba, pre122 vs dc1 (all calls 0-5), to locate where the G1R
ramp (pre122 > 18.5) can act at this pair.
Usage: python work/analysis/critic3/q05_pair.py CALL [--table]"""
import sys

import numpy as np

from q00_lib import load, SH, HA, ROOT, state_str, apref, edit_term

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402


def dc_rows(d, idx):
    tr = d["tr"]
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{d['call']:03d}.npz"))
    out = []
    for i in idx:
        r = d["rows"][i]
        gs = goombas(tr["picture"][r], int(z["camera_x"][r]), z["mario_col_pred"][r])
        xb = int(d["x_before"][i])
        out.append([cx - xb - 8 for cx, nb, nd in gs if cx - xb - 8 > -20])
    return out


if "--table" in sys.argv:
    print("PAIR zone (x 1440-1540), ground rows (feet 70-74, not ascending), detected dc1 bins -> pre122 (all calls 0-5)")
    allv = []
    for call in range(6):
        d = load(call)
        m = np.flatnonzero((d["x_before"] >= 1440) & (d["x_before"] < 1540) & (d["mario_row_bottom"] >= 70)
                           & (d["mario_row_bottom"] <= 74) & (d["ascending"] == 0))
        dcs = dc_rows(d, m)
        for i, dc in zip(m, dcs):
            if dc:
                allv.append((call, int(d["episode"][i]), int(d["step"][i]), int(d["x_before"][i]), dc[0],
                             float(d["pre4"][i, 5] + 18.5), int(d["a_held_prev"][i]), float(d["dx_prev"][i])))
    a = np.array([(v[4], v[5]) for v in allv])
    for lo, hi in ((-20, 10), (10, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40), (40, 52), (52, 80), (80, 200)):
        k = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if k.any():
            v = a[k, 1]
            print(f"  dc1 [{lo:4d},{hi:4d}): n {k.sum():3d}  pre122 median {np.median(v):6.2f}  max {v.max():6.2f}  "
                  f"> 18.5: {(v > 18.5).sum()}")
    print("\nrows with pre122 > 16 (call, ep, step, x, dc1, pre122, A held before, dx_prev):")
    for v in allv:
        if v[5] > 16:
            print(f"  c{v[0]} e{v[1]} s{v[2]} x{v[3]} dc1 {v[4]:+.0f} pre122 {v[5]:.2f} Aprev {v[6]} dx_prev {v[7]:.0f}")
    sys.exit()

call = int(sys.argv[1])
d = load(call)
q4 = d["Q_try4"].astype(np.float64)
g4 = q4.argmax(1)
tg, t12 = edit_term(d, "G1R"), edit_term(d, "U12")
g_nog, g_no12 = (q4 - tg).argmax(1), (q4 - t12).argmax(1)
h122 = np.maximum(d["pre4"][:, 122].astype(np.float64), 0)
q_noe = q4.copy()
q_noe[:, 5] -= 0.6 * h122
g_noe = q_noe.argmax(1)
ap = apref(q4)
summ = []
for ep in range(30):
    if d["res"]["episodes"][ep]["max_x"] < 1440:
        continue
    m = np.flatnonzero((d["episode"] == ep) & (d["x_before"] >= 1424) & (d["x_before"] <= 1600))
    if not len(m):
        continue
    stretch = [m[0]]
    for k in m[1:]:
        if d["step"][k] == d["step"][stretch[-1]] + 1:
            stretch.append(k)
        else:
            break
    mx = d["res"]["episodes"][ep]["max_x"]
    print(f"\n=== call {call} ep {ep}: max x {mx}")
    first_js = None
    dcs_all = dc_rows(d, stretch)
    for i, dcs in zip(stretch, dcs_all):
        xb = int(d["x_before"][i])
        js = bool(d["jump_start"][i])
        tags = []
        if g_nog[i] != g4[i]:
            tags.append("G1R")
        if g_no12[i] != g4[i]:
            tags.append("U12")
        if g_noe[i] != g4[i]:
            tags.append("E122")
        if js and first_js is None and xb >= 1440:
            first_js = (xb, round(dcs[0]) if dcs else None, ",".join(tags), SH[d["action"][i]] + ("*" if d["random"][i] else ""))
        print(f"s{d['step'][i]:3d} x{xb:5d} dx{d['dx'][i]:5.1f} ft{d['mario_row_bottom'][i]:3d} {state_str(d, i):4s} "
              f"{'J' if js else ' '} Ap{d['a_held_prev'][i]:2d} rec {SH[d['action'][i]]:>3s}{'*' if d['random'][i] else ' '} "
              f"g4 {SH[g4[i]]:>3s} -G1R {SH[g_nog[i]]:>3s} -U12 {SH[g_no12[i]]:>3s} -E122 {SH[g_noe[i]]:>3s} "
              f"aP {ap[i]:+6.2f} p122 {d['pre4'][i, 122]:6.2f} rb {tg[i, 3]:5.2f} dc {' '.join(f'{v:+.0f}' for v in dcs)} "
              f"{('<- ' + ','.join(tags)) if tags else ''}")
    summ.append((ep, mx, first_js))
print("\nsummary (first jump start at x >= 1440: x, dc1, deciding edits, action):")
for ep, mx, fj in summ:
    out = "PASSED" if mx > 1560 else "died"
    print(f"  e{ep:2d}: {out:6s} max x {mx}; first jump {fj}")
