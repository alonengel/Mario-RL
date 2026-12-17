"""Post-pit-2 Goomba pair (x ~1440-1560): every arrival of a call, per decision, with the unit-122 vote (E122).
Columns: step, x, dx, feet, state, A held before, recorded action (* random), try3 greedy, try3-without-E122 greedy,
h122, a_pref (try3), detected ground Goombas as centre distance dc = Goomba centre - (x + 8) (pairs/goomba.py).
Summary per arrival: first jump start at x >= 1440 (x, dc1, by E122?), outcome (passed = max x > 1560).
Usage: python work/analysis/critic2/k07_pair.py CALL"""
import sys

import numpy as np

from k00_lib import load, SH, HA, ROOT, state_str, apref

sys.path.insert(0, str(ROOT / "work" / "analysis" / "pairs"))
from goomba import goombas  # noqa: E402

call = int(sys.argv[1])
d = load(call)
tr = d["tr"]
z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
h = np.maximum(d["pre3"].astype(np.float64), 0)
q3 = d["Q_try3"].astype(np.float64)
g3 = q3.argmax(1)
qm = q3.copy()
qm[:, 5] -= 0.6 * h[:, 122]
gm = qm.argmax(1)
ap = apref(q3)
summ = []
for ep in range(30):
    if d["res"]["episodes"][ep]["max_x"] < 1440:
        continue
    m = np.flatnonzero((d["episode"] == ep) & (d["x_before"] >= 1424) & (d["x_before"] <= 1600))
    # first contiguous stretch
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
    for i in stretch:
        r = d["rows"][i]
        cam = int(z["camera_x"][r])
        gs = goombas(tr["picture"][r], cam, z["mario_col_pred"][r])
        xb = int(d["x_before"][i])
        dcs = [cx - xb - 8 for cx, nb, nd in gs if cx - xb - 8 > -20]
        js = bool(d["jump_start"][i])
        if js and first_js is None and xb >= 1440:
            first_js = (xb, dcs[0] if dcs else np.nan, gm[i] != g3[i] and not d["random"][i], SH[d["action"][i]],
                        d["random"][i])
        tag = "<-E122" if (gm[i] != g3[i]) else ""
        print(f"s{d['step'][i]:3d} x{xb:5d} dx{d['dx'][i]:5.1f} ft{d['mario_row_bottom'][i]:3d} {state_str(d, i):4s} "
              f"{'J' if js else ' '} Ap{d['a_held_prev'][i]:2d} rec {SH[d['action'][i]]:>3s}{'*' if d['random'][i] else ' '} "
              f"g3 {SH[g3[i]]:>3s} g3-E122 {SH[gm[i]]:>3s} h122 {h[i,122]:5.1f} aP {ap[i]:+6.2f} "
              f"dc {' '.join(f'{v:+.0f}' for v in dcs)} {tag}")
    summ.append((ep, mx, first_js))
print("\nsummary (first jump start at x >= 1440: x, dc1, decided by E122, action):")
for ep, mx, fj in summ:
    out = "PASSED" if mx > 1560 else "died"
    print(f"  e{ep:2d}: {out:6s} max x {mx}; first jump {fj}")
