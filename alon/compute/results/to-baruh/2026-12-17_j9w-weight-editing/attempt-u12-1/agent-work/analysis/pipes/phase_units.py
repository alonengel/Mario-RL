"""Mean hidden activation per vertical phase, for the trained units, and their A-vs-nonA push.
Usage: python phase_units.py CALL
Phases (rows with Mario reliably found unless noted):
  GRUN   on ground, dx >= 4, qmax >= 5, not at a pipe base
  GSLOW  on ground, |dx| < 4, qmax >= 5
  BASE   on ground at x 715..723 or 890..899
  TOP2   on ground on top of pipe 2 (x 594..640, feet row 53..57)
  J0     take-off decision (jump_start)
  A1     1st decision after take-off (A held at take-off), rising
  A2     2nd, A3 3rd (A held continuously), rising
  A4+    rising (dy <= -1), k >= 4 or unknown take-off
  APEX   airborne, |dy| <= 1
  D      descending dy >= 2, not landing
  LAND   landing rows
  STUCK  qmax < 5 (any)
"""
import sys
import numpy as np
from common import load, base, HERE

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
res, tr, z = load(call)
w = base()
W9 = w["9.weight"].astype(np.float64)
H = tr["hidden"].astype(np.float64)
xb = tr["x_before"]
K = dict(np.load(HERE / f"ksince_{call:03d}.npz"))
ks = K["ksince"]
rel = z["mario_reliable"].astype(bool)
og = z["on_ground"].astype(bool)
dy = z["dy"]
dx = z["dx"]
qm = z["qmax"]
rb = z["mario_row_bottom"]
base_x = ((xb >= 715) & (xb <= 723)) | ((xb >= 890) & (xb <= 899))
ph = {
    "GRUN": rel & og & (dx >= 4) & (qm >= 5) & ~base_x,
    "GSLOW": rel & og & (np.abs(dx) < 4) & (qm >= 5),
    "BASE": og & base_x,
    "TOP2": og & (xb >= 594) & (xb <= 640) & (rb >= 53) & (rb <= 57),
    "J0": z["jump_start"].astype(bool),
    "A1": (ks == 1) & (dy < 0),
    "A2": (ks == 2) & (dy < 0),
    "A3": (ks == 3) & (dy < 0),
    "A4+": rel & ~og & (dy <= -1) & ~((ks >= 1) & (ks <= 3)),
    "APEX": rel & ~og & (np.abs(dy) <= 1),
    "D": rel & ~og & (dy >= 2) & ~z["landing"].astype(bool),
    "LAND": z["landing"].astype(bool),
    "STUCK": qm < 5,
}
for k, m in ph.items():
    print(f"{k:6s} {int(m.sum()):5d} rows  mean a_pref {z['a_pref'][m].mean():+.2f}  frac greedy-A {z['greedy_holds_A'][m].mean():.2f}")
M = np.array([H[m].mean(0) for m in ph.values()])  # (P, 512)
names = list(ph.keys())
nonA = [0, 1, 3, 6, 8, 10, 11]
pushA = W9[[2, 4, 5]].mean(0) - W9[nonA].mean(0)  # mean A-action minus mean non-A action weight
pushRAB0 = W9[4] - W9[0]
rowl2 = np.sqrt((w["7.weight"].astype(np.float64) ** 2).sum(1))
trained = np.flatnonzero(rowl2 > 2)
print(f"\n{len(trained)} trained units (7.weight row L2 > 2)")

asc = (M[names.index("A1")] + M[names.index("A2")] + M[names.index("A3")]) / 3
desc = M[names.index("D")]
grun = M[names.index("GRUN")]
bas = M[names.index("BASE")]
stk = M[names.index("STUCK")]
hdr = "unit " + " ".join(f"{k:>6s}" for k in names) + " | pushA  RAB-0 | rowL2"


def show(units, title):
    print("\n" + title)
    print(hdr)
    for u in units:
        print(f"{u:4d} " + " ".join(f"{M[p, u]:6.2f}" for p in range(len(names))) + f" | {pushA[u]:+.3f} {pushRAB0[u]:+.3f} | {rowl2[u]:.2f}")


sel = trained
s1 = asc[sel] - np.maximum(desc[sel], np.maximum(grun[sel], np.maximum(bas[sel], stk[sel])))
show(sel[np.argsort(-s1)][:20], "Units most active in early ascent (A1-A3) relative to max(D, GRUN, BASE, STUCK):")
s2 = asc[sel] - desc[sel]
show(sel[np.argsort(-s2)][:15], "Units: early ascent minus descent (largest):")
show(sel[np.argsort(s2)][:15], "Units: descent minus early ascent (largest):")
# contribution to A-pref per phase from all units (mean)
print("\nMean A-pref decomposition per phase (mean over rows of sum_u h_u*pushA_u) and top units")
for p, k in enumerate(names):
    c = M[p] * pushA
    o = np.argsort(c)
    print(f"{k:6s} total {c.sum():+6.2f} | neg " + " ".join(f"{u}:{c[u]:+.2f}" for u in o[:5]) + " | pos " + " ".join(f"{u}:{c[u]:+.2f}" for u in o[::-1][:5]))
np.savez(HERE / f"phase_means_{call:03d}.npz", M=M, names=np.array(names))
