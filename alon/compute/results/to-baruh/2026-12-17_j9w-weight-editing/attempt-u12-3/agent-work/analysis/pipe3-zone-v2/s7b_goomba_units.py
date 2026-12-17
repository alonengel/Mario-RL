"""Regime-controlled version of s7: both groups restricted to running rows (recorded Qmax > 20) so that 'Goomba
near' is not confounded with 'stuck at a pipe'. Also u122 / u139 / u227 / u93 profiles by Goomba offset."""
import numpy as np

from p3c import HERE, load_trace, exact_hidden
from p3c import auc

Z = np.load(HERE / "goomba_rel.npz")
X, PH, BEH, AHD, CALL, EP = Z["x"], Z["ph"], Z["beh"], Z["ahd"], Z["call"], Z["ep"]
H, Q = [], []
for call in (0, 1):
    rows, h, q = exact_hidden(call)
    H.append(h)
    Q.append(q)
H = np.concatenate(H).astype(np.float64)
QM = np.concatenate(Q).max(1)
G = PH == 0
AIR = (PH == 1) | (PH == 2)
run = QM > 20
none = (BEH < -80) & (AHD > 100)
zone = (X >= 560) & (X <= 920)
tests = {
    "B' zone G run: ahead[5,45] vs none": (zone & G & run & (AHD >= 5) & (AHD <= 45) & (BEH < -60), zone & G & run & none),
    "C' zone air run: ahead[-5,45] (or under) vs none": (zone & AIR & run & (((AHD >= 0) & (AHD <= 45)) | (BEH >= -5)), zone & AIR & run & none),
    "D1' all G run: behind[-40,-5] vs none": ((X >= 150) & G & run & (BEH >= -40) & (BEH <= -5) & (AHD > 60), (X >= 150) & G & run & none),
    "D1'' all air run: behind[-40,-5] vs none": ((X >= 150) & AIR & run & (BEH >= -40) & (BEH <= -5) & (AHD > 60), (X >= 150) & AIR & run & none),
    "D2' all G run: ahead[5,45] vs none": ((X >= 150) & G & run & (AHD >= 5) & (AHD <= 45) & (BEH < -60), (X >= 150) & G & run & none),
}
for name, (g1, g2) in tests.items():
    print(f"\n=== {name}: n1 {g1.sum()} (games {len(np.unique(EP[g1] + 100 * CALL[g1]))}), n2 {g2.sum()}")
    m1, m2 = H[g1].mean(0), H[g2].mean(0)
    cand = np.flatnonzero((m1 > 1) | (m2 > 1))
    res = sorted(((auc(H[g1, u], H[g2, u]), u) for u in cand), reverse=True)
    show = res[:7] + [r for r in res[-3:] if r not in res[:7]]
    for a, u in show:
        print(f"  u{u:<4d} mean {m1[u]:6.2f} vs {m2[u]:6.2f}  frac>1 {(H[g1, u] > 1).mean():.2f} vs {(H[g2, u] > 1).mean():.2f}  AUC {a:.2f}")
print("\nunit profiles by nearest Goomba offset (standing rows, x >= 150, any regime):")
bins = [(-80, -40), (-40, -20), (-20, -5), (-5, 5), (5, 20), (20, 40), (40, 80), (80, 200)]
for u in (122, 139, 227, 93, 335, 379):
    s = []
    for lo, hi in bins:
        if hi <= 0:
            m = G & (X >= 150) & (BEH >= lo) & (BEH < hi) & (AHD > 60)
        elif lo >= 0:
            m = G & (X >= 150) & (AHD >= lo) & (AHD < hi) & (BEH < -60)
        else:
            m = G & (X >= 150) & ((AHD < hi) | (BEH >= lo))
        s.append(f"[{lo},{hi}) {H[m, u].mean():5.1f}/{(H[m, u] > 1).mean():.2f} n{m.sum()}")
    print(f"  u{u}: " + "  ".join(s))
