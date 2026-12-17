"""Selected unit activations along the last decisions of each of the 11 call-001 deaths (exact hidden).
python work/analysis/pipe3-zone-v2/s11_units_rows.py [N_LAST]"""
import sys

import numpy as np

from p3c import EPS_ALL, HERE, SHORT, load_trace, exact_hidden

U = [122, 227, 15, 429, 447, 102, 148, 93, 129, 189, 153, 70, 448, 89, 349, 367, 463, 230]
n_last = int(sys.argv[1]) if len(sys.argv) > 1 else 8
t, _ = load_trace(1)
rows, h, q = exact_hidden(1)
j_of = {r: j for j, r in enumerate(rows)}
P = np.load(HERE / "lab_001.npz")
L = np.load(HERE / "loc_001.npz")
print("ep  pos    x act  ph  f  goomba   " + " ".join(f"{u:>5d}" for u in U))
for e in EPS_ALL:
    r = np.flatnonzero(t["episode"] == e)
    for p in range(max(0, len(r) - n_last), len(r)):
        i = r[p]
        if i not in j_of:
            continue
        hh = h[j_of[i]]
        off = L["gx"][i][np.isfinite(L["gx"][i])] - t["x_before"][i]
        off = off[(off > -60) & (off < 80)]
        o = f"{int(round(off[np.argmin(np.abs(off))])):+d}" if len(off) else "  -"
        print(f"{e:2d} {p:4d} {t['x_before'][i]:4d} {SHORT[t['action'][i]]:>4s}{'*' if t['random'][i] else ' '} {'GUDA?'[P['phase'][i]]} {P['f'][i]:2d} {o:>5s}    "
              + " ".join(f"{hh[u]:5.1f}" for u in U))
    print()
