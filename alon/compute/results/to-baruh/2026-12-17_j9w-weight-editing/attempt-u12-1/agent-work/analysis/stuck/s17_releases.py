"""Policy releases of A near pipes (base greedy is a non-A action right after an A action, q<10, x near pipes 2-4)
versus the trap rows. For candidate units u: need_u = (qmax - Q[RA]) / h_u.
A unit separates well if traps need a SMALLER delta than the releases (so a delta between keeps releases).
Usage: python work/analysis/stuck/s17_releases.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, SHORT, HOLDS_A  # noqa: E402

D = load(0)
H, Q, lab, z, ep, st, xb = D["H"], D["Q"], D["lab"], D["z"], D["ep"], D["st"], D["xb"]
g = Q.argmax(1)
qm = Q.max(1)
near = ((xb >= 540) & (xb <= 600)) | ((xb >= 640) & (xb <= 724)) | ((xb >= 820) & (xb <= 900))
rel = (~HOLDS_A[g]) & (z["a_held_prev"] == 1) & (qm < 10) & near & (g != 2)
traps = np.isin(lab, ["P2TOP", "EDGE812"])
print(f"policy-release rows near pipes (q<10): {rel.sum()}  by episode: {np.bincount(ep[rel], minlength=30).tolist()}")
for i in np.flatnonzero(rel)[:40]:
    print(f"   ep {ep[i]:2d} step {st[i]:4d} x {xb[i]:4d} {lab[i]:8s} feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} "
          f"greedy {SHORT[g[i]]:>3s} qmax {qm[i]:5.2f} RA def {qm[i]-Q[i,2]:.2f} | h349 {H[i,349]:5.1f} h367 {H[i,367]:5.1f} h379 {H[i,379]:5.1f} h463 {H[i,463]:5.1f}")
for u in [349, 367, 379, 322, 432]:
    nt = (qm[traps] - Q[traps, 2]) / np.maximum(H[traps, u], 1e-3)
    nr = (qm[rel] - Q[rel, 2]) / np.maximum(H[rel, u], 1e-3)
    print(f"unit {u}: traps need p50 {np.percentile(nt,50):.3f} p95 {np.percentile(nt,95):.3f} p99 {np.percentile(nt,99):.3f} | "
          f"releases need p5 {np.percentile(nr,5):.3f} p25 {np.percentile(nr,25):.3f} p50 {np.percentile(nr,50):.3f}")
