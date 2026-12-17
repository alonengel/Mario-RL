"""Unit 227 at greedy-Left decisions (step 3, non-random rows, calls 0-4): sizes for a 'no Left over a tall pipe' copy.

Usage: python p17_u227left.py [T]   (default T = 16)
Prints (a) the 15 highest pre227 values among greedy-Left rows with x < 736 (EARLY), (b) all greedy-Left rows with
x 736-897 and pre227 > 14 (P3), (c) the TARGET rows (x 898-965, feet <= 66, before the pipe-4 landing) with the Left
lead over the best non-Left action, h = pre227 - T and the veto per unit needed (lead / h), (d) all greedy-Left rows
with x > 965 and pre227 > 12 (LATE). The veto is applied to L, L+A, L+B, L+A+B.
"""
import sys

import numpy as np

from p1lib import HERE, CALLS, cache, load, HOLDS_L, SHORT

T = float(sys.argv[1]) if len(sys.argv) > 1 else 16.0
zz = np.load(HERE / "zones.npz")
recs = []
for call in CALLS:
    c = cache(call)
    res, tr, z = load(call)
    rows = c["rows"]
    g = c["q"].argmax(1)
    for k, i in enumerate(rows):
        if tr["random"][i] or not HOLDS_L[g[k]]:
            continue
        q = c["q"][k]
        lead = q[HOLDS_L].max() - q[~HOLDS_L].max()
        alt = int(np.flatnonzero(~HOLDS_L)[q[~HOLDS_L].argmax()])
        recs.append((call, int(tr["episode"][i]), int(tr["step"][i]), int(tr["x_before"][i]), int(z["mario_row_bottom"][i]),
                     SHORT[g[k]], float(lead), SHORT[alt], float(c["pre"][k, 227]), int(zz[f"zone_{call}"][i]),
                     bool(z["on_ground"][i])))
recs = np.array(recs, dtype=object)
X = recs[:, 3].astype(int)
RB = recs[:, 4].astype(int)
P = recs[:, 8].astype(float)
Zn = recs[:, 9].astype(int)


def show(r):
    h = r[8] - T
    need = r[6] / h if h > 0 else float("nan")
    return (f"c{r[0]} e{r[1]:2d} s{r[2]:3d} x {r[3]:4d} feet {r[4]:3d} {'G' if r[10] else 'a'} {r[5]:4s} lead {r[6]:5.2f} "
            f"(next {r[7]:4s}) pre227 {r[8]:6.2f} h {max(h, 0):5.2f} need/unit {need:5.2f}")


early = X < 736
print(f"(a) EARLY greedy-Left rows: {early.sum()}, pre227 max {P[early].max():.2f}; top 15:")
for j in np.argsort(-P[early])[:15]:
    print("   " + show(recs[early][j]))
p3 = (X >= 736) & (X < 898)
print(f"\n(b) P3 greedy-Left rows: {p3.sum()}, with pre227 > 14: {(p3 & (P > 14)).sum()}, > T: {(p3 & (P > T)).sum()}")
for j in np.flatnonzero(p3 & (P > 14)):
    print("   " + show(recs[j]))
tgt = (X >= 898) & (X <= 965) & (RB >= 0) & (RB <= 66) & np.isin(Zn, [0, 1])
print(f"\n(c) TARGET rows: {tgt.sum()}, pre227 > T: {(tgt & (P > T)).sum()}; quantiles of pre227 "
      f"{np.quantile(P[tgt], [0, 0.1, 0.25, 0.5]).round(2)}")
needs = []
for j in np.flatnonzero(tgt):
    print("   " + show(recs[j]))
    h = P[j] - T
    needs.append(recs[j][6] / h if h > 0 else np.inf)
needs = np.array(needs)
print(f"   needed veto per unit: quartiles {np.quantile(needs[np.isfinite(needs)], [0.25, 0.5, 0.75, 0.9]).round(2)}, "
      f"max finite {needs[np.isfinite(needs)].max():.2f}, not covered (h <= 0) {np.isinf(needs).sum()}")
late = X > 965
print(f"\n(d) LATE greedy-Left rows: {late.sum()}, pre227 max {P[late].max():.2f}; rows above 12:")
for j in np.flatnonzero(late & (P > 12)):
    print("   " + show(recs[j]))
other_tgt = (X >= 898) & (X <= 965) & ~tgt
print(f"\n(e) other greedy-Left rows at x 898-965 (ground or after the landing): {other_tgt.sum()}")
for j in np.flatnonzero(other_tgt):
    print("   " + show(recs[j]))
