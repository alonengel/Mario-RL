"""Which hidden units are active approaching / over the pits, and how selective they are.
Uses the recorded hidden activations (trace.npz) of both calls (units 1..511 are the same function of the
observation in base and try1; unit 0 is C1 in call 1). Playing rows only (qmax >= 5) for the 'elsewhere' baseline.

Zones (level x of Mario, d = last standing x - x, last standing x = 1100 / 1372):
  P1G  pit-1 run-up at ground level (feet 70-74), d in [0, 80]
  P1A  pit-1 run-up airborne (feet <= 69), x in [1000, 1100]
  P1O  over pit 1, x in (1100, 1136)
  P2G, P2A, P2O  same for pit 2 (x in [1272,1372], (1372,1424))
  ELSE playing rows with x < 960 or 1150 <= x < 1260 or x >= 1440
  ELSE_G / ELSE_A  the same split by ground level / airborne
Prints for each live unit: mean in each zone, 99th percentile and max elsewhere, the share of zone rows above
that 99th percentile, and the 9.weight column (centred) of the step-1 network.
Usage: python unit_zones.py [SORTKEY]  (SORTKEY = P1G (default) / P2G / P1A / P2A)"""
import sys
import numpy as np
from pitlib import load, SHORT, load_weights, TRY1

key = sys.argv[1] if len(sys.argv) > 1 else "P1G"
H, X, RB, QM, CALL = [], [], [], [], []
for call in (0, 1):
    res, tr, z = load(call)
    H.append(tr["hidden"].astype(np.float32))
    X.append(tr["x_before"])
    RB.append(z["mario_row_bottom"])
    QM.append(z["qmax"])
    CALL.append(np.full(len(tr["x_before"]), call))
H = np.concatenate(H)
X = np.concatenate(X)
RB = np.concatenate(RB)
QM = np.concatenate(QM)
CALL = np.concatenate(CALL)
gl = (RB >= 70) & (RB <= 74)
air = (RB >= 0) & (RB <= 69)
zones = {
    "P1G": gl & (X >= 1020) & (X <= 1100),
    "P1A": air & (X >= 1000) & (X <= 1100),
    "P1O": (X > 1100) & (X < 1136),
    "P2G": gl & (X >= 1292) & (X <= 1372),
    "P2A": air & (X >= 1272) & (X <= 1372),
    "P2O": (X > 1372) & (X < 1424),
}
els = (QM >= 5) & ((X < 960) | ((X >= 1150) & (X < 1260)) | (X >= 1440))
zones["ELSE_G"] = els & gl
zones["ELSE_A"] = els & air
zones["ELSE"] = els
for k, m in zones.items():
    print(f"{k:7s} rows {m.sum():6d}")
live = np.flatnonzero(H.max(0) > 0)
print("live units:", len(live))
w = load_weights(TRY1)
W9 = w["9.weight"]
W9c = W9 - W9.mean(0, keepdims=True)
p99 = np.percentile(H[els], 99, axis=0)
mx = H[els].max(0)
rows = []
for u in live:
    mz = {k: H[m, u].mean() for k, m in zones.items()}
    frac = {k: (H[zones[k], u] > p99[u]).mean() for k in ("P1G", "P1A", "P2G", "P2A")}
    rows.append((u, mz, frac))
rows.sort(key=lambda r: -(r[1][key] - r[1]["ELSE"]) / (np.sqrt(H[els, r[0]].var()) + 1e-3))
print(f"\nsorted by (mean {key} - mean ELSE) / sd ELSE")
print("unit   P1G   P1A   P1O   P2G   P2A   P2O | ELSE_G ELSE_A  ELSE  p99E  maxE | >p99: P1G P1A P2G P2A | W9 centred top+ / top-")
for u, mz, frac in rows[:40]:
    c = W9c[:, u]
    o = np.argsort(-c)
    ws = f"{SHORT[o[0]]} {c[o[0]]:+.2f} {SHORT[o[1]]} {c[o[1]]:+.2f} / {SHORT[o[-1]]} {c[o[-1]]:+.2f} {SHORT[o[-2]]} {c[o[-2]]:+.2f}"
    print(f"{u:4d} {mz['P1G']:5.1f} {mz['P1A']:5.1f} {mz['P1O']:5.1f} {mz['P2G']:5.1f} {mz['P2A']:5.1f} {mz['P2O']:5.1f} |"
          f" {mz['ELSE_G']:5.1f}  {mz['ELSE_A']:5.1f} {mz['ELSE']:5.1f} {p99[u]:5.1f} {mx[u]:5.1f} |"
          f"  {frac['P1G']:.2f} {frac['P1A']:.2f} {frac['P2G']:.2f} {frac['P2A']:.2f} | {ws}")
