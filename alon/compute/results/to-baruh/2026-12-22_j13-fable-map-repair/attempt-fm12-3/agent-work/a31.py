"""Pit features: conv3 features in the bottom row of cells (R=6) that fire when the ground is missing below (row 11 empty)
inside the cell's receptive field, on REAL states.  Also their rate when there is no pit (by Mario situation)."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); ok = L["ok"]
t, _ = load_trace(0)
s, valid = stacks(t); sk = s[keepidx]
r0, r1, r2, r3 = rows.T
tau = 0.5
A = c3 > tau
for C in (3, 4):
    lo, hi = max(0, 2 * C - 2), min(15, 2 * C + 2)
    gap_new = (sk[:, 3, 11, lo:hi + 1] == 0).any(1)
    gap_any = (sk[:, :, 11, lo:hi + 1] == 0).any(axis=(1, 2))
    nogap = ~gap_any
    print(f"\ncell (6,{C}) sees cols {lo}..{hi}: states with pit there (newest frame) {gap_new.sum()}, none in any frame {nogap.sum()}")
    Pg = A[ok & gap_new][:, :, 6, C].mean(0); Pn = A[ok & nogap][:, :, 6, C].mean(0)
    o = np.argsort(-(Pg - Pn))[:14]
    for k in o:
        x = c3[ok & gap_new, k, 6, C]
        print(f"   ch {k:2d}: P(>0.5 | pit) {Pg[k]:.2f}  P(>0.5 | no pit) {Pn[k]:.2f}  mean act with pit {x.mean():.2f} p10 {np.percentile(x, 10):.2f}")
# the landing features themselves, conditional on pit / no pit, Mario in air vs landing
C = 3
for name, (k, R, Cc) in {"58@63": (58, 6, 3), "23@64": (23, 6, 4), "44@64": (44, 6, 4), "0@63": (0, 6, 3), "24@64": (24, 6, 4), "33@64": (33, 6, 4)}.items():
    lo, hi = 2 * Cc - 2, 2 * Cc + 2
    gap_any = (sk[:, :, 11, lo:hi + 1] == 0).any(axis=(1, 2))
    v = c3[:, k, R, Cc] > tau
    air = ok & (r3 <= 9)
    print(f"{name}: air&pit {v[air & gap_any].mean():.2f} (n={int((air & gap_any).sum())}) air&no-pit {v[air & ~gap_any].mean():.3f} (n={int((air & ~gap_any).sum())})")
