"""Print try3 pre-activations of chosen units (and restricted copies) at chosen rows of a call, with state and a_pref.
Usage: python work/analysis/landing/la13_rows.py CALL "EP:S0-S1[,EP:S0-S1...]" U [U:R0-R1:C0-C1 ...]"""
import sys

import numpy as np

from lalib import HERE, load, feats, load_weights, NETS, SH, HA

call = int(sys.argv[1])
spec = sys.argv[2]
units = sys.argv[3:]
w = load_weights(NETS["try3"])
d = load(call)
F = np.asarray(feats(call), dtype=np.float64)
cols = []
for us in units:
    p = us.split(":")
    u = int(p[0])
    mask = np.ones((7, 7), bool)
    if len(p) > 1:
        mask[:] = False
        r0, r1 = (int(v) for v in p[1].split("-"))
        c0, c1 = (int(v) for v in p[2].split("-"))
        mask[r0:r1 + 1, c0:c1 + 1] = True
    row = (w["7.weight"][u].astype(np.float64).reshape(64, 7, 7) * mask[None]).reshape(-1)
    cols.append((us, row, float(w["7.bias"][u])))
q = d["Q3"].astype(np.float64)
ap = q[:, HA].max(1) - q[:, ~HA].max(1)
print("ep  step     x  ft st Aprev rec  try3  a_pref | " + " ".join(f"{c[0]:>12s}" for c in cols))
for part in spec.split(","):
    e, rng_ = part.split(":")
    s0, s1 = (int(v) for v in rng_.split("-"))
    for k in np.flatnonzero((d["episode"] == int(e)) & (d["step"] >= s0) & (d["step"] <= s1)):
        v = "G" if d["s_on_ground"][k] else ("^" if d["s_ascending"][k] else ("v" if d["s_descending"][k] else "-"))
        vals = [F[k] @ r + b for _, r, b in cols]
        print(f"{d['episode'][k]:2d} {d['step'][k]:5d} {d['x_before'][k]:5d} {d['s_mario_row_bottom'][k]:3d} {v}  {d['s_a_held_prev'][k]:3d} "
              f"{SH[d['action'][k]]:>4s}{'*' if d['random'][k] else ' '} {SH[q[k].argmax()]:>4s} {ap[k]:7.2f} | " +
              " ".join(f"{x:12.2f}" for x in vals))
    print()
