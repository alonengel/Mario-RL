"""Pre-activations (7.weight @ features + 7.bias) of chosen units at labelled rows: GOOD = rows where holding/pressing A
helps (early ascent of pipe-3/4 run-up jumps), BAD = rows where an A press/hold hurts (pre-landing, landing frame
with a useful release), plus reference sets (base, stuck, top of pipe 2, running on ground near pipes).
Usage: python gate_check.py CALL U1,U2,..."""
import sys
import numpy as np
from common import load, base, features, obs_for, valid_rows, SHORT, HERE

call = int(sys.argv[1])
units = [int(u) for u in sys.argv[2].split(",")]
res, tr, z = load(call)
w = base()
W7, b7 = w["7.weight"].astype(np.float64), w["7.bias"].astype(np.float64)
ep, st, xb = tr["episode"], tr["step"], tr["x_before"]
GOOD = [(1, 78), (13, 75), (23, 81), (9, 80), (9, 81), (15, 72), (17, 87), (17, 88), (17, 89), (22, 137), (24, 78), (24, 79),
        (24, 80), (21, 106), (5, 175), (2, 316), (9, 96), (12, 233), (20, 105), (20, 117)]
BAD = [(21, 103), (22, 135), (20, 103), (10, 296), (10, 298), (25, 68), (28, 77), (4, 90), (4, 91), (3, 69), (3, 70), (5, 101),
       (5, 102), (18, 66), (18, 67), (12, 194), (2, 289), (9, 78), (13, 73), (23, 79), (1, 76)]


def idx_of(pairs):
    out = []
    for e, s in pairs:
        m = np.flatnonzero((ep == e) & (st == s))
        if m.size:
            out.append(m[0])
    return np.array(out)


vr = valid_rows(tr)
gi, bi = idx_of(GOOD), idx_of(BAD)
gi = gi[np.isin(gi, vr)]
bi = bi[np.isin(bi, vr)]
Fg = features(w, obs_for(tr, gi)).astype(np.float64)
Fb = features(w, obs_for(tr, bi)).astype(np.float64)
Pg = Fg @ W7[units].T + b7[units]
Pb = Fb @ W7[units].T + b7[units]
hdr = " ".join(f"{u:>7d}" for u in units)
print(f"GOOD rows (hold A helps)          | {hdr}")
for k, i in enumerate(gi):
    print(f"  ep {ep[i]:2d} s {st[i]:4d} x {xb[i]:4d} row {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:3.0f} {'G' if z['on_ground'][i] else '.'} | "
          + " ".join(f"{v:7.2f}" for v in Pg[k]))
print(f"BAD rows (A press/hold hurts)     | {hdr}")
for k, i in enumerate(bi):
    print(f"  ep {ep[i]:2d} s {st[i]:4d} x {xb[i]:4d} row {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:3.0f} {'G' if z['on_ground'][i] else '.'} | "
          + " ".join(f"{v:7.2f}" for v in Pb[k]))
# reference sets from recorded hidden (post-ReLU) means
H = tr["hidden"].astype(np.float64)
og = z["on_ground"].astype(bool)
refs = {"BASE": og & (((xb >= 715) & (xb <= 723)) | ((xb >= 890) & (xb <= 899))),
        "STUCK": z["qmax"] < 5,
        "TOP2": og & (xb >= 594) & (xb <= 640) & (z["mario_row_bottom"] >= 53) & (z["mario_row_bottom"] <= 57),
        "GRUN": og & (z["qmax"] >= 20) & (z["dx"] >= 4)}
for k, m in refs.items():
    print(f"  {k:5s} post-ReLU mean: " + " ".join(f"{H[m][:, u].mean():7.2f}" for u in units)
          + " | frac>0: " + " ".join(f"{(H[m][:, u] > 0).mean():.2f}" for u in units))
