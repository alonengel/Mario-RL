"""Debug: staircase approach, Mario on the ground, pit begins in map column 15: old vs. narrowed pit-ahead unit, by x and motion."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
SS, XX = [], []
for call in (5, 6, 7, 8):
    t, r = load_trace(call)
    s, valid = stacks(t)
    k = np.flatnonzero(valid & (t["step"] < 450) & (t["x_before"] >= 2280) & (t["x_before"] <= 2460))
    SS.append(s[k]); XX.append(t["x_before"][k])
S = np.concatenate(SS); X = np.concatenate(XX)
ok = np.array([all((S[i, f] == 3).sum() == 1 for f in range(4)) for i in range(len(S))])
S, X = S[ok], X[ok]
pos = np.array([[np.argwhere(S[i, f] == 3)[0] for f in range(4)] for i in range(len(S))])
r3 = pos[:, 3, 0]; mc = pos[:, 3, 1]
P = S[:, 3]
gr = np.array([(r3[i] + 1 <= 12 and P[i][r3[i] + 1, mc[i]] == 1) for i in range(len(S))])
pitcol = (P[:, 11, :] == 0) & (P[:, 12, :] == 0)
first = np.where(pitcol.any(1), pitcol.argmax(1), 99)
static = (S[:, 0] == S[:, 3]).all(axis=(1, 2)) & (S[:, 2] == S[:, 3]).all(axis=(1, 2))
c3, _ = feats(w, S)
old = np.maximum(sum(c3[:, k, 6, 7] for k in (52, 58, 23, 0, 34)) - 0.5, 0)
new = np.maximum(c3[:, 58, 6, 7] + c3[:, 34, 6, 7] - 0.8, 0)
m = gr & (first == 15)
print("ground, pit col 15: n", int(m.sum()), "| static", int((m & static).sum()), "| Mario row hist", np.bincount(r3[m], minlength=11), "| x pct 5/50/95", np.percentile(X[m], [5, 50, 95]))
for lab, mm in (("moving", m & ~static), ("static", m & static)):
    if mm.sum():
        print(f"  {lab}: n={int(mm.sum())} old active {np.mean(old[mm] > 0):.2f} mean {old[mm].mean():.2f} | new active {np.mean(new[mm] > 0):.2f} mean {new[mm].mean():.2f} | ch58 {c3[mm, 58, 6, 7].mean():.2f} ch34 {c3[mm, 34, 6, 7].mean():.2f} ch52 {c3[mm, 52, 6, 7].mean():.2f}")
        for r in (10, 9, 8, 7):
            mr = mm & (r3 == r)
            if mr.sum():
                print(f"      Mario row {r}: n={int(mr.sum())} old {np.mean(old[mr] > 0):.2f}/{old[mr].mean():.2f} new {np.mean(new[mr] > 0):.2f}/{new[mr].mean():.2f} x median {np.median(X[mr]):.0f}")
