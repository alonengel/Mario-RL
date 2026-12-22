"""Absolute-coordinate tuning of conv3 features for Mario in a given column (default 7):
P(feature > tau | Mario's newest row r, motion class).  Lists features that respond to one motion class only."""
import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
col = int(sys.argv[1]) if len(sys.argv) > 1 else 7
tau = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); fall, rise, sg, sa, ok = L["fall"], L["rise"], L["sg"], L["sa"], L["ok"]
t, _ = load_trace(0)
s, valid = stacks(t); sk = s[keepidx]
def mcol(p):
    ms = np.argwhere(p == 3); return ms[:, 1].max() if len(ms) else -1
mc = np.array([[mcol(sk[i, f]) for f in range(4)] for i in range(len(sk))])
mr = rows[:, 3]
incol = ok & (mc[:, 3] == col)
still = sg | sa
cls = {"rise": rise, "fall": fall, "still": still}
A = c3 > tau
ROWS = list(range(2, 11))
P = np.zeros((3, len(ROWS), 64, 7, 8)); Nn = np.zeros((3, len(ROWS)), int)
for ci, (cn, cm) in enumerate(cls.items()):
    for ri, r in enumerate(ROWS):
        m = incol & cm & (mr == r)
        Nn[ci, ri] = m.sum()
        if m.sum() >= 5:
            P[ci, ri] = A[m].mean(0)
        else:
            P[ci, ri] = np.nan
other = A[ok & ~incol].mean(0)
print(f"Mario col {col}: counts per (class,row) rows {ROWS}:\n rise {Nn[0]}\n fall {Nn[1]}\n still {Nn[2]}")
np.savez(f"work/tuning_col{col}.npz", P=P, N=Nn, other=other)
Cs = [c for c in range(8) if abs(2 * c - col) <= 3]
def show(label, pos_ci):
    neg = [i for i in range(3) if i != pos_ci]
    print(f"\n==== features for {label} with Mario at col {col}: for each row, the features with P(active|{label}, row) high and max P over all other (class,row) low")
    for ri, r in enumerate(ROWS):
        if np.isnan(P[pos_ci, ri]).all():
            continue
        pos = P[pos_ci, ri]
        negmax = np.nanmax(P[neg], axis=(0, 1))
        # same class at other rows is fine
        score = pos - np.maximum(negmax, other)
        sc = np.full_like(score, -9); sc[:, :, Cs] = score[:, :, Cs]
        idx = np.argsort(-sc.ravel())[:6]
        print(f" row {r} (n={Nn[pos_ci, ri]}):")
        for i in idx:
            k, R, C = np.unravel_index(i, sc.shape)
            same = P[pos_ci, :, k, R, C]
            print(f"    ch {k:2d} cell ({R},{C}) P {pos[k, R, C]:.2f} | max other-class {negmax[k, R, C]:.2f} | Mario elsewhere {other[k, R, C]:.2f} | same class by row {np.round(same, 2)}")
show("rise", 0); show("fall", 1)
