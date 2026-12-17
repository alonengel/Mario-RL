"""Which units could switch left off in the late level? For every unit: the maximum pre-activation over all rows with
x < XB (calls 0-3, step-2 = base pre-activations for live units), and for the step-2 greedy-left rows (non-random) with
x >= XL: how many exceed that maximum, by sub-zone. Ranked by coverage.
Usage: python work/analysis/lateleft/ll06_unit_scan.py [XB=950] [XL=950]"""
import sys
import numpy as np
from lllib import load, LEFT, left_lead

XB = float(sys.argv[1]) if len(sys.argv) > 1 else 950
XL = float(sys.argv[2]) if len(sys.argv) > 2 else 950
SUB = [("p4", 898, 950), ("p4desc", 950, 990), ("pit1", 990, 1140), ("block", 1140, 1290), ("pit2", 1290, 1440),
       ("gpair", 1440, 1560), ("far", 1560, 5000)]
pre_e, pre_l, sub_l, late_all, late_sub = [], [], [], [], []
for call in (0, 1, 2, 3):
    d = load(call)
    tr, rows, pre, q2 = d["tr"], d["rows"], d["pre"], d["q2"]
    x = tr["x_before"][rows]
    rnd = tr["random"][rows]
    early = x < XB
    pre_e.append(pre[early].max(0))
    gl = (q2.argmax(1) >= 6) & (q2.argmax(1) <= 9) & ~rnd & (x >= XL)
    pre_l.append(pre[gl])
    s = np.full(len(x), -1)
    for i, (_, lo, hi) in enumerate(SUB):
        s[(x >= lo) & (x < hi)] = i
    sub_l.append(s[gl])
    late_all.append(pre[x >= XL])
    late_sub.append(s[x >= XL])
emax = np.max(pre_e, 0)
P = np.concatenate(pre_l)
S = np.concatenate(sub_l)
LA = np.concatenate(late_all)
LS = np.concatenate(late_sub)
print(f"early region x < {XB}: max pre per unit; late greedy-left rows (x >= {XL}, step-2, non-random): {len(P)}")
print("by sub-zone:", {SUB[i][0]: int((S == i).sum()) for i in range(len(SUB))})
cov = (P > emax[None, :]).sum(0)
order = np.argsort(-cov)
print(f"{'unit':>4s} {'emax':>6s} {'cover':>5s} " + " ".join(f"{n:>6s}" for n, _, _ in SUB) +
      " | late rows active (all)  | excess p50 among covered")
for u in order[:30]:
    if cov[u] == 0:
        break
    c = [int(((S == i) & (P[:, u] > emax[u])).sum()) for i in range(len(SUB))]
    la = [int(((LS == i) & (LA[:, u] > emax[u])).sum()) for i in range(len(SUB))]
    ex = P[P[:, u] > emax[u], u] - emax[u]
    print(f"{u:4d} {emax[u]:6.1f} {cov[u]:5d} " + " ".join(f"{v:6d}" for v in c) +
          " | " + " ".join(f"{v:4d}" for v in la) + f" | {np.median(ex):5.2f}")
