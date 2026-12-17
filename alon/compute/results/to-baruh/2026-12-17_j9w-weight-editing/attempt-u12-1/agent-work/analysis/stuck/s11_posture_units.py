"""Search for hidden units that separate postures (falling vs standing vs rising) inside stuck situations, and
units that separate left-edge traps from pipe bases. Statistics only.
Usage: python work/analysis/stuck/s11_posture_units.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base  # noqa: E402

res, tr = load_call(0)
c = np.load(HERE / "cache_000.npz")
rows, H, Q = c["rows"], c["H"].astype(np.float64), c["Q"].astype(np.float64)
z = {k: v[rows] for k, v in np.load(HERE.parent / "state" / "state_000.npz").items()}
xb = tr["x_before"][rows]
qmax = Q.max(1)
dy = z["dy"]
og, air = z["on_ground"].astype(bool), z["airborne"].astype(bool)
stand = og & (np.abs(np.nan_to_num(dy, nan=9)) <= 1)
fall = air & (dy >= 2)
rise = air & (dy <= -2)
stuck = qmax < 5
W9 = base()["9.weight"]
l2 = np.linalg.norm(base()["7.weight"], axis=1)


def report(name, A, B, n=12):
    ma, mb = H[A].mean(0), H[B].mean(0)
    sa, sb = H[A].std(0), H[B].std(0)
    # separation score: (ma - mb) / pooled std
    d = (ma - mb) / np.sqrt(0.5 * (sa ** 2 + sb ** 2) + 1e-6)
    print(f"=== {name}: nA {A.sum()} nB {B.sum()}")
    for u in np.argsort(-d)[:n]:
        fa = np.mean(H[A, u] > 0.5)
        fb = np.mean(H[B, u] > 0.5)
        print(f"   unit {u:3d} d {d[u]:5.2f} meanA {ma[u]:6.2f} meanB {mb[u]:6.2f} | frac>0.5 A {fa:.2f} B {fb:.2f} | "
              f"rowL2 {l2[u]:.2f} | W9 RA {W9[2,u]:+.3f} RB {W9[3,u]:+.3f} RAB {W9[4,u]:+.3f} LAB {W9[9,u]:+.3f}")


report("stuck FALL vs stuck STAND", stuck & fall, stuck & stand)
report("stuck STAND vs stuck FALL", stuck & stand, stuck & fall)
report("stuck RISE vs stuck FALL", stuck & rise, stuck & fall)
leftedge = stuck & (z["mario_screen_x"] <= 12)
pipebase = stuck & (((xb >= 715) & (xb <= 724)) | ((xb >= 880) & (xb <= 900))) & og
report("stuck LEFT-EDGE vs stuck PIPE-BASE", leftedge, pipebase)
report("stuck PIPE-BASE vs stuck LEFT-EDGE", pipebase, leftedge)
# global falling detector, all rows: fall vs (stand|rise)
report("ALL rows FALL vs STAND", fall, stand)
