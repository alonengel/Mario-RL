"""Compare hidden-unit contributions to dq = Q1-Q0 between groups of traced decisions (baseline)."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz"))
d = (w["9.weight"][1] - w["9.weight"][0]).astype(np.float64)
db = float(w["9.bias"][1] - w["9.bias"][0])
t = dict(np.load(ROOT / "log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float64)
ep, x = t["episode"], t["x_before"]
q = t["q"].astype(float); dq = q[:, 1] - q[:, 0]
C = H * d  # contributions
def rows(pairs):
    out = []
    for e, xx in pairs:
        i = np.flatnonzero((ep == e) & (x == xx))
        out.append(int(i[0]))
    return np.array(out)
# A: bad early takeoffs (on ground, marginal dq, x 1026-1046)
A = rows([(1, 1039), (2, 1028), (7, 1029), (9, 1046), (10, 1029), (11, 1026), (14, 1032), (18, 1038), (27, 1033)])
# A0: on-ground states slightly before (dq ~ 0 or negative)
A0 = rows([(1, 1032), (2, 1021), (7, 1022), (10, 1022), (11, 1019), (14, 1025), (27, 1026), (15, 1034), (24, 1035)])
# F: flat-ground earlier (x~1000, dq negative)
F = rows([(1, 1004), (2, 1007), (7, 1001), (11, 1005), (15, 999), (24, 1000), (25, 1005)])
# B: good takeoffs nearer the pit
B = rows([(3, 1071), (5, 1072), (20, 1071), (29, 1071), (23, 1050), (15, 1041), (24, 1042)])
print("bias diff", round(db, 3))
for name, g in [("A early", A), ("A0 before", A0), ("F flat", F), ("B good", B)]:
    print(f"{name:10s} dq: {np.round(dq[g], 2)}  recon: {np.round(C[g].sum(1) + db, 2)}")
mA, mA0, mF, mB = C[A].mean(0), C[A0].mean(0), C[F].mean(0), C[B].mean(0)
print("\nunits with largest |contribution| in A (early takeoff):")
for h in np.argsort(-np.abs(mA))[:20]:
    print(f" u{h:3d} d={d[h]:+.2f} | meanC A={mA[h]:+.2f} A0={mA0[h]:+.2f} F={mF[h]:+.2f} B={mB[h]:+.2f} | act A={H[A, h].mean():.2f} F={H[F, h].mean():.2f} B={H[B, h].mean():.2f}")
print("\nunits whose contribution rises most from F (flat) to A (early takeoff):")
for h in np.argsort(-(mA - mF))[:15]:
    print(f" u{h:3d} d={d[h]:+.2f} | meanC A={mA[h]:+.2f} A0={mA0[h]:+.2f} F={mF[h]:+.2f} B={mB[h]:+.2f} | act A={H[A, h].mean():.2f} F={H[F, h].mean():.2f} B={H[B, h].mean():.2f}")
print("\nunits that separate B (good) from A (early) most:")
for h in np.argsort(-(mB - mA))[:15]:
    print(f" u{h:3d} d={d[h]:+.2f} | meanC A={mA[h]:+.2f} A0={mA0[h]:+.2f} F={mF[h]:+.2f} B={mB[h]:+.2f} | act A={H[A, h].mean():.2f} F={H[F, h].mean():.2f} B={H[B, h].mean():.2f}")
